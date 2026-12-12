"""PDC Assignment 2 - Food-101 classifier, trained on Kaggle GPU T4 x2 with DistributedDataParallel.

Two cases (decided by what is in the checkpoint dataset):
  * First run  (no model.pt yet): ImageNet-pretrained ResNet-50, all of train.txt, EPOCHS_FULL epochs on 2 GPUs.
                                  Afterwards one extra epoch on 1 GPU, only to measure the 1-GPU vs 2-GPU speedup.
  * Later runs (model.pt exists):  load it and train EPOCHS_RETRAIN more epochs on the new batch rows
                                  plus RETRAIN_EXTRA random images from train.txt.
Both cases evaluate top-1 accuracy on test.txt and write model.pt + metrics.json to /kaggle/working.

This file is both the orchestrator (run by Kaggle) and the DDP worker (started by torchrun with LOCAL_RANK set).
"""
import csv, json, math, os, random, subprocess, sys, time
from pathlib import Path

STUDENT_ID = "FA23-BCS-003"
EXPECTED_BATCH = ""     # Jenkins fills in the batch name before pushing, so a stale dataset version is caught
EPOCHS_FULL = 16
EPOCHS_RETRAIN = 5
RETRAIN_EXTRA = 30000
BATCH_PER_GPU = 96
LR_FULL = 0.04          # SGD, global batch 192, 1 warm-up epoch then cosine
LR_RETRAIN = 0.004      # small LR so the fine-tune does not wreck what was learned
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/pdc")


# ----------------------------------------------------------------------------------------------------------
# DDP worker
# ----------------------------------------------------------------------------------------------------------
def worker(job_path):
    import torch, torch.nn as nn, torch.distributed as dist, torchvision
    import torchvision.transforms as T
    from torch.utils.data import Dataset, DataLoader, DistributedSampler
    from PIL import Image

    job = json.loads(Path(job_path).read_text())
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True
    root = job["image_root"]

    def read_items(p):
        out = []
        for line in Path(p).read_text().splitlines():
            rel, y = line.split("\t")
            out.append((rel, int(y)))
        return out

    # CPU side only decodes + crops; normalisation happens on the GPU (keeps the 4 Kaggle CPUs from bottlenecking)
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.PILToTensor()])
    test_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.PILToTensor()])   # same as app/model.py

    class DS(Dataset):
        def __init__(self, items, tf):
            self.items, self.tf = items, tf
        def __len__(self):
            return len(self.items)
        def __getitem__(self, i):
            rel, y = self.items[i]
            with Image.open(f"{root}/{rel}.jpg") as im:
                return self.tf(im.convert("RGB")), y

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
    def prep(x):
        return ((x.to(dev, non_blocking=True).float() - mean) / std).contiguous(memory_format=torch.channels_last)

    model = torchvision.models.resnet50(weights="IMAGENET1K_V2" if job["init"] == "imagenet" else None)
    model.fc = nn.Linear(model.fc.in_features, job["num_classes"])
    if job["init"] != "imagenet":
        ck = torch.load(job["init"], map_location="cpu")
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()})
    model = model.to(dev, memory_format=torch.channels_last)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local])

    nw = job["workers"]
    ds = DS(read_items(job["train_list"]), train_tf)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=job["seed"], drop_last=True)
    dl = DataLoader(ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=nw, pin_memory=True,
                    drop_last=True, persistent_workers=True, prefetch_factor=4)
    epochs, base_lr = job["epochs"], job["lr"]
    total_steps, warm = len(dl) * epochs, len(dl) * job["warmup_epochs"]
    def lr_at(s):
        if s < warm:
            return base_lr * (s + 1) / warm
        return base_lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))

    opt = torch.optim.SGD(ddp.parameters(), lr=base_lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    if rank == 0:
        print(f"[worker] world={world} images={len(ds)} steps/epoch={len(dl)} epochs={epochs} "
              f"batch/gpu={BATCH_PER_GPU} loader_workers/gpu={nw}", flush=True)

    step, epoch_secs = 0, []
    dist.barrier()
    t_train = time.time()
    for ep in range(epochs):
        sampler.set_epoch(ep)
        ddp.train()
        t0 = time.time()
        tot = torch.zeros(3, device=dev)            # loss*n, correct, n
        for i, (x, y) in enumerate(dl):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x, y = prep(x), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = ddp(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            n = float(y.numel())
            tot += torch.stack([loss.detach().float() * n, (out.argmax(1) == y).sum().float(),
                                torch.tensor(n, device=dev)])
            step += 1
            if rank == 0 and ep == 0 and i % 100 == 0:
                print(f"  epoch 1 step {i}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        torch.cuda.synchronize()
        dist.all_reduce(tot)
        dt = time.time() - t0
        epoch_secs.append(dt)
        if rank == 0:
            print(f"epoch {ep + 1}/{epochs}  {dt:.1f}s  {tot[2].item() / dt:.0f} img/s  "
                  f"loss {tot[0].item() / tot[2].item():.3f}  train_acc {tot[1].item() / tot[2].item():.4f}", flush=True)
    train_seconds = time.time() - t_train

    acc, eval_seconds = None, 0.0
    if job.get("test_list"):
        t0 = time.time()
        test = read_items(job["test_list"])[rank::world]       # exact split, no padding duplicates
        tdl = DataLoader(DS(test, test_tf), batch_size=256, num_workers=nw, pin_memory=True)
        model.eval()
        c = torch.zeros(2, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in tdl:
                y = y.to(dev, non_blocking=True)
                out = model(prep(x))
                c += torch.stack([(out.argmax(1) == y).sum().float(), torch.tensor(float(y.numel()), device=dev)])
        dist.all_reduce(c)
        acc = c[0].item() / c[1].item()
        eval_seconds = time.time() - t0
        if rank == 0:
            print(f"test top-1 accuracy = {acc:.4f} on {int(c[1].item())} images ({eval_seconds:.0f}s)", flush=True)

    if rank == 0:
        if job.get("out_model"):
            sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
            torch.save({"arch": "resnet50", "classes": job["classes"], "state_dict": sd}, job["out_model"])
        Path(job["result"]).write_text(json.dumps({
            "world": world, "epoch_seconds": epoch_secs, "train_seconds": train_seconds,
            "eval_seconds": eval_seconds, "accuracy": acc}))
    dist.barrier()
    dist.destroy_process_group()


# ----------------------------------------------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------------------------------------------
def scan_inputs():
    """Walk /kaggle/input (skipping the 101k image folders) and find the pieces we need."""
    food_root, split_dir, batches, ckpt = None, None, [], None
    for dirpath, dirnames, filenames in os.walk(INPUT):
        d = Path(dirpath)
        dirnames[:] = [x for x in dirnames if x not in ("images", "__MACOSX")]
        if d.name == "meta" and "classes.txt" in filenames and (d.parent / "images").is_dir():
            food_root = d.parent
        elif "train.txt" in filenames and "test.txt" in filenames and d.name != "meta":
            split_dir = d
        batches += [d / f for f in filenames if f.startswith("batch_") and f.endswith(".csv")]
        if "model.pt" in filenames:
            ckpt = d
    return food_root, split_dir, batches, ckpt


def run_ddp(job, ngpu):
    TMP.mkdir(parents=True, exist_ok=True)
    jp = TMP / f"job_{job['name']}.json"
    jp.write_text(json.dumps(job))
    env = dict(os.environ, NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}",
           str(SELF), "--job", str(jp)]
    t0 = time.time()
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"torchrun failed with code {r.returncode}")
    res = json.loads(Path(job["result"]).read_text())
    res["wall_seconds"] = time.time() - t0
    return res


def write_items(path, items):
    Path(path).write_text("\n".join(f"{rel}\t{y}" for rel, y in items))


def main():
    import torch, torchvision
    t_kernel = time.time()
    subprocess.run(["nvidia-smi", "-L"])
    ngpu = torch.cuda.device_count()
    print(f"GPU count: {ngpu}  ({', '.join(torch.cuda.get_device_name(i) for i in range(ngpu))})", flush=True)
    if ngpu == 0:
        raise SystemExit("No GPU - enable GPU T4 x2 for this kernel")
    cpus = os.cpu_count() or 4

    food_root, split_dir, batches, ckpt_dir = scan_inputs()
    print(f"food-101: {food_root}\nsplit: {split_dir}\nbatches: {batches}\ncheckpoint: {ckpt_dir}", flush=True)
    if not food_root or not split_dir:
        raise SystemExit("Food-101 or the train/test split dataset is not attached")

    classes = sorted(l.strip() for l in open(food_root / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    def load_split(name):
        ids = [l.strip() for l in open(split_dir / name) if l.strip()]
        return [(i, cidx[i.split("/")[0]]) for i in ids]
    train, test = load_split("train.txt"), load_split("test.txt")
    print(f"train={len(train)} test={len(test)} classes={len(classes)}", flush=True)

    TMP.mkdir(parents=True, exist_ok=True)
    write_items(TMP / "test.lst", test)
    common = dict(image_root=str(food_root / "images"), classes=classes, num_classes=len(classes),
                  test_list=str(TMP / "test.lst"), seed=random.randrange(1 << 30))
    OUT.mkdir(parents=True, exist_ok=True)

    if ckpt_dir is None:
        # ---------------- first run: full training ----------------
        torchvision.models.resnet50(weights="IMAGENET1K_V2")      # download weights once, before the workers start
        write_items(TMP / "train.lst", train)
        res = run_ddp(dict(common, name="full", train_list=str(TMP / "train.lst"), init="imagenet",
                           epochs=EPOCHS_FULL, lr=LR_FULL, warmup_epochs=1, workers=max(1, cpus // ngpu),
                           out_model=str(OUT / "model.pt"), result=str(TMP / "res_full.json")), ngpu)
        # ---------------- speedup measurement: one epoch on a single GPU ----------------
        one = run_ddp(dict(common, name="one_gpu", train_list=str(TMP / "train.lst"), init="imagenet",
                           test_list=None, epochs=1, lr=LR_FULL, warmup_epochs=1, workers=max(1, cpus),
                           out_model=None, result=str(TMP / "res_one.json")), 1)
        two_ep = res["epoch_seconds"]
        metrics = {
            "accuracy": round(res["accuracy"], 4),
            "model_version": "build-0",
            "trained_on_batch": "none",
            "gpus": ngpu,
            "train_minutes": round(res["wall_seconds"] / 60, 1),
            "student_id": STUDENT_ID,
            "epochs": EPOCHS_FULL,
            "train_images": len(train),
            "epoch_seconds_2gpu": [round(s, 1) for s in two_ep],
            "one_epoch_seconds_1gpu": round(one["epoch_seconds"][0], 1),
            "one_epoch_seconds_2gpu": round(two_ep[0], 1),
            "speedup_epoch1": round(one["epoch_seconds"][0] / two_ep[0], 2),
            "speedup_vs_median_2gpu_epoch": round(one["epoch_seconds"][0] / sorted(two_ep)[len(two_ep) // 2], 2),
        }
    else:
        # ---------------- retrain: previous model + new batch + 30k train images ----------------
        prev = json.loads((ckpt_dir / "metrics.json").read_text()) if (ckpt_dir / "metrics.json").exists() else {}
        if not batches:
            raise SystemExit("checkpoint found but no batch_*.csv in the data dataset")
        batch = sorted(batches, key=lambda p: p.name)[-1]
        if EXPECTED_BATCH:
            match = [p for p in batches if p.stem == EXPECTED_BATCH]
            if not match:
                raise SystemExit(f"expected {EXPECTED_BATCH}.csv but the data dataset has {batches}")
            batch = match[0]
        rows, skipped = [], 0
        with open(batch, newline="") as f:
            for r in csv.DictReader(f):
                iid, lab = (r.get("image_id") or "").strip(), (r.get("label") or "").strip()
                if lab in cidx and (food_root / "images" / f"{iid}.jpg").exists():
                    rows.append((iid, cidx[lab]))
                else:
                    skipped += 1
        rng = random.Random()
        items = rows + rng.sample(train, min(RETRAIN_EXTRA, len(train)))
        rng.shuffle(items)
        print(f"retrain on {batch.name}: {len(rows)} batch rows (+{skipped} skipped) + "
              f"{len(items) - len(rows)} train.txt images", flush=True)
        write_items(TMP / "retrain.lst", items)
        res = run_ddp(dict(common, name="retrain", train_list=str(TMP / "retrain.lst"),
                           init=str(ckpt_dir / "model.pt"), epochs=EPOCHS_RETRAIN, lr=LR_RETRAIN,
                           warmup_epochs=0, workers=max(1, cpus // ngpu),
                           out_model=str(OUT / "model.pt"), result=str(TMP / "res_retrain.json")), ngpu)
        metrics = {
            "accuracy": round(res["accuracy"], 4),
            "model_version": "pending",                       # Jenkins sets build-$BUILD_NUMBER
            "trained_on_batch": batch.stem,
            "gpus": prev.get("gpus", ngpu),                    # describes the first full run: never changes
            "train_minutes": prev.get("train_minutes"),
            "student_id": STUDENT_ID,
            "previous_accuracy": prev.get("accuracy"),
            "retrain_gpus": ngpu,
            "retrain_minutes": round(res["wall_seconds"] / 60, 1),
            "retrain_images": len(items),
            "epoch_seconds_retrain": [round(s, 1) for s in res["epoch_seconds"]],
        }
    metrics["kernel_minutes"] = round((time.time() - t_kernel) / 60, 1)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("metrics.json:\n" + json.dumps(metrics, indent=2), flush=True)


SELF = Path(globals().get("__file__") or "/kaggle/src/script.py").resolve()

if __name__ == "__main__":
    if "--job" in sys.argv:
        worker(sys.argv[sys.argv.index("--job") + 1])
    else:
        main()
