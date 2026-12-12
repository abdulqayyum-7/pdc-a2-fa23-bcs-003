FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CPU-only PyTorch keeps the image ~1 GB instead of ~5 GB with CUDA
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/main.py .
# model.pt + metrics.json come from the Kaggle training run (kaggle kernels output), so /accuracy
# always describes the model that is actually inside this image
COPY model/model.pt model/metrics.json ./model/

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
