#!/bin/bash
# Jenkins Freestyle "Execute shell" step for FA23-BCS-003 (same text is pasted into the job).
# Credentials come from Jenkins Credentials via "Use secret text(s) or file(s)":
#   KAGGLE_API_TOKEN            (Secret text,              id kaggle-api-token)
#   DOCKERHUB_USER / DOCKERHUB_TOKEN (Username with password, id dockerhub)
set -euo pipefail

ROLL=fa23-bcs-003
KUSER=abdulqayyum07
DATA_DS=$KUSER/$ROLL-data
CKPT_DS=$KUSER/$ROLL-checkpoint
KERNEL=$KUSER/$ROLL-food101-train
IMAGE=abdulqayyum7/$ROLL-food101
APP_URL=http://localhost:8000
CONTAINER=food101-app
export KAGGLE_API_TOKEN

wait_dataset_ready() {            # $1 = dataset ref
  sleep 15
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 | tail -n1 | tr -d '[:space:]')
    echo "  dataset $1 status: $s"
    [ "$s" = "ready" ] && return 0
    [ "$s" = "error" ] && { echo "dataset processing failed"; return 1; }
    sleep 10
  done
  echo "dataset not ready after 10 minutes"; return 1
}

echo "=== (1) Find the batch file added/changed by the latest commit ==="
git log -1 --oneline
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n1 || true)
if [ -z "$BATCH" ]; then
  echo "No new batch file under data/ in the latest commit - nothing to retrain."
  exit 0
fi
BNAME=$(basename "$BATCH" .csv)
echo "New batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"

STAGE=$WORKSPACE/.stage_data
rm -rf "$STAGE" && mkdir -p "$STAGE"
cp train.txt test.txt "$BATCH" "$STAGE/"
printf '{"title": "%s-data", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$DATA_DS" > "$STAGE/dataset-metadata.json"
kaggle datasets version -p "$STAGE" -m "$BNAME (Jenkins build $BUILD_NUMBER)" -q
wait_dataset_ready "$DATA_DS"

echo "=== (2) Start retraining on Kaggle (GPU T4 x2) ==="
sed -i "s/^EXPECTED_BATCH = .*/EXPECTED_BATCH = \"$BNAME\"/" kaggle/train.py
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
git checkout -- kaggle/train.py

echo "=== (3) Poll the Kaggle run (40 minute timeout once it runs; up to 30 minutes in Kaggle's GPU queue) ==="
START=$(date +%s)
RUN_START=""
sleep 60
while true; do
  ST=$(kaggle kernels status "$KERNEL" 2>&1 | tail -n1)
  NOW=$(date +%s)
  ELAPSED=$(( NOW - START ))
  echo "  [$((ELAPSED / 60))m$((ELAPSED % 60))s] $ST"
  case "$ST" in
    *COMPLETE*) break ;;
    *ERROR*|*CANCEL*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$WORKSPACE/kaggle_fail" -q || true
                      tail -c 3000 "$WORKSPACE"/kaggle_fail/*.log 2>/dev/null || true; exit 1 ;;
    *RUNNING*) if [ -z "$RUN_START" ]; then RUN_START=$NOW; echo "  GPU session started after $((ELAPSED / 60)) min in Kaggle's queue"; fi ;;
  esac
  if [ -z "$RUN_START" ] && [ "$ELAPSED" -gt 1800 ]; then echo "Kaggle did not start the GPU session within 30 minutes"; exit 1; fi
  if [ -n "$RUN_START" ] && [ $(( NOW - RUN_START )) -gt 2400 ]; then echo "Kaggle run did not finish within 40 minutes"; exit 1; fi
  sleep 30
done

echo "=== (4) Download model.pt and metrics.json ==="
OUT=$WORKSPACE/model
rm -rf "$OUT" && mkdir -p "$OUT"
kaggle kernels output "$KERNEL" -p "$OUT" -q
test -f "$OUT/model.pt" && test -f "$OUT/metrics.json"
grep -ho 'GPU count: [^"\\]*' "$OUT"/*.log | head -n1 || true
grep -ho 'test top-1 accuracy[^"\\]*' "$OUT"/*.log | head -n1 || true
python3 - "$OUT/metrics.json" "$BNAME" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["trained_on_batch"] == sys.argv[2], f"model was trained on {m['trained_on_batch']}, expected {sys.argv[2]}"
EOF

echo "=== Gate: compare with the running app ==="
NEW=$(python3 -c "import json; print(json.load(open('$OUT/metrics.json'))['accuracy'])")
CUR=$(curl -s --max-time 10 "$APP_URL/accuracy" | python3 -c "import sys, json; print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "new accuracy = $NEW, running app accuracy = $CUR"

if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$CUR') else 1)"; then
  python3 - "$OUT/metrics.json" "build-$BUILD_NUMBER" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); m["model_version"] = sys.argv[2]
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
  echo "=== Build and push Docker image ==="
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker logout

  echo "=== Replace the running container ==="
  docker rm -f "$CONTAINER" || true
  docker run -d --name "$CONTAINER" --restart always -p 8000:8000 "$IMAGE:build-$BUILD_NUMBER"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 3; done
  echo

  echo "=== Save the new checkpoint to Kaggle ==="
  CK=$WORKSPACE/.stage_ckpt
  rm -rf "$CK" && mkdir -p "$CK"
  cp "$OUT/model.pt" "$OUT/metrics.json" "$CK/"
  printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$CK/dataset-metadata.json"
  kaggle datasets version -p "$CK" -m "build-$BUILD_NUMBER ($BNAME, acc $NEW)" -q
  wait_dataset_ready "$CKPT_DS"
  docker image prune -f > /dev/null || true
  echo "model deployed"
else
  echo "model rejected"
fi
