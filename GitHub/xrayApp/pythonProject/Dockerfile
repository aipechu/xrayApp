FROM python:3.11-slim

# Install system packages needed by scikit-image, PIL, etc.
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your application code
COPY app.py .

# Cloud Run will send $PORT; default to 8080
ENV PORT=8080

# Use gunicorn in production
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8080", "app:app"]
