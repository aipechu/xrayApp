FROM python:3.11-slim

# -------------------------------------------------------------------
# Base OS + system deps
# -------------------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system packages needed by scikit-image, Pillow, etc. + wget
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# -------------------------------------------------------------------
# Python deps
# -------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -------------------------------------------------------------------
# Download TorchXRayVision weights into its cache dir
# For root in the container, TorchXRayVision cache is usually:
#   /root/.torchxrayvision/models_data
# PSPNet() and DenseNet(...) will look here via xrv.utils.get_cache_dir()
# -------------------------------------------------------------------
RUN mkdir -p /root/.torchxrayvision/models_data && \
    cd /root/.torchxrayvision/models_data && \
    wget -q https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt && \
    wget -q https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth

# Enable segmentation inside the container
ENV ENABLE_SEGMENTATION=1

# -------------------------------------------------------------------
# App code
# -------------------------------------------------------------------
COPY . .

# Run your custom download script at build time
RUN python download.py

# Cloud Run will inject $PORT; default 8080 is fine for local
ENV PORT=8080

# Gunicorn entrypoint
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8080", "app:app"]
