# Use Ubuntu LTS (24.04 “Noble” – ships with Python 3.12)
FROM ubuntu:24.04

# -------------------------------------------------------------------
# Base OS + system deps
# -------------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Make "python" and "pip" point to the system Python 3
RUN ln -s /usr/bin/python3 /usr/local/bin/python && \
    ln -s /usr/bin/pip3 /usr/local/bin/pip

WORKDIR /app

# -------------------------------------------------------------------
# Python deps (virtualenv)
# -------------------------------------------------------------------
# Create venv so we keep system Python clean
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# -------------------------------------------------------------------
# App code
# -------------------------------------------------------------------
COPY . .

# Enable segmentation inside the container
ENV ENABLE_SEGMENTATION=0

# Cloud Run will inject $PORT; default 8080 is fine for local
ENV PORT=8080

# Warm up TorchXRayVision weights so they are cached in the image
RUN python -c "import torchxrayvision as xrv; xrv.models.DenseNet(weights='densenet121-res224-all')"

# -------------------------------------------------------------------
# Gunicorn entrypoint
# -------------------------------------------------------------------
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8080", "app:app"]
