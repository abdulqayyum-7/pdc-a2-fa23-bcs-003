# PDC Assignment 2 — Food-101 on Kaggle T4 x2, served with Docker, retrained by Jenkins

**Student:** FA23-BCS-003 · **Docker Hub:** [`abdulqayyum7/fa23-bcs-003-food101`](https://hub.docker.com/r/abdulqayyum7/fa23-bcs-003-food101)

## Pipeline

```
git push data/batch_XX.csv ──► GitHub webhook ──► Jenkins (EC2, port 8080)
   1. git diff HEAD~1 HEAD -- data/  → new batch?          (none → stop)
   2. kaggle datasets version  (train.txt, test.txt, batch) → wait until ready
   3. kaggle kernels push -p kaggle/  --accelerator NvidiaTeslaT4   (ResNet-50, DDP on 2× T4)
   4. poll kaggle kernels status (40 min timeout) → kaggle kernels output → model.pt + metrics.json
   5. gate: new accuracy  >  curl $APP_URL/accuracy ?
        yes → docker build, push :latest + :build-N, replace container, new checkpoint version → "model deployed"
        no  → "model rejected"
```

## Layout

| Path | What |
|---|---|
| `config/FA23-BCS-003.json` | personal config (seed, fractions) |
| `split.py` | instructor's split script (unchanged) → `train.txt` (70,700) / `test.txt` (20,200) |
| `data/` | data batches pushed by the grader (`image_id,label`) |
| `kaggle/train.py` | training script: first run = 16 epochs on train.txt; later runs = 5 epochs on batch + 30,000 train images |
| `kaggle/kernel-metadata.json` | Kaggle kernel: GPU, internet, Food-101 + data + checkpoint datasets |
| `app/main.py` | FastAPI: `GET /accuracy`, `POST /predict` (field `image`) |
| `Dockerfile` | CPU-only PyTorch image; bakes in `model.pt` + `metrics.json` |
| `jenkins/build.sh` | the Jenkins "Execute shell" build step |

## Kaggle resources

* Kernel: `abdulqayyum07/fa23-bcs-003-food101-train`
* Datasets (private): `abdulqayyum07/fa23-bcs-003-data` (split + current batch), `abdulqayyum07/fa23-bcs-003-checkpoint` (deployed `model.pt` + `metrics.json`)

## Run the app locally

```bash
# model/model.pt and model/metrics.json from `kaggle kernels output abdulqayyum07/fa23-bcs-003-food101-train -p model`
docker build -t food101 .
docker run -p 8000:8000 food101
curl localhost:8000/accuracy
curl -F image=@pizza.jpg localhost:8000/predict
```
