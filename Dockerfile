# Video to 3D: local app (CPU steps) that rents a RunPod GPU for the training step.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libegl1 libgomp1 libglib2.0-0 libx11-6 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch for step 6 (feature finding): ~200 MB instead of ~2.5 GB with CUDA
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt flask==3.1.*
COPY . .
# HF_HOME: the detector model (~600 MB) is downloaded on the first run and kept in ./runs/hf_cache
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data PORT=8080 HF_HOME=/data/hf_cache
EXPOSE 8080
VOLUME /data
CMD ["python", "app/server.py"]
