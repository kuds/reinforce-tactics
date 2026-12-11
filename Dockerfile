FROM nvidia/cuda:13.5.0-cudnn-runtime-ubuntu24.04

# Install Python (Ubuntu 24.04 ships Python 3.12) and headless libs for opencv-python
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 marks the system Python as externally managed (PEP 668);
# inside a single-purpose container installing straight into it is fine.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Pre-install PyTorch built for CUDA 12.6 to match the base image (default PyPI
# torch>=2.15 bundles CUDA 13.2 wheels, duplicating multi-GB CUDA libraries and
# risking host driver mismatches on Vertex AI). Upgrade setuptools and filelock
# from PyPI afterwards since PyTorch's index mirrors older versions.
RUN pip3 install --no-cache-dir --upgrade pip "setuptools>=84.1.0" \
    && pip3 install --no-cache-dir "torch>=2.11.0" --index-url https://download.pytorch.org/whl/cu126 \
    && pip3 install --no-cache-dir --upgrade "filelock>=4.3.0"

# Copy requirements
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy game code
COPY . .

# Install game with cloud extras (google-cloud-storage for artifact sync)
RUN pip3 install --no-cache-dir -e ".[cloud]"

# Run as a non-root user with ownership of /app for checkpoints, models, and logs.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

# The entrypoint wraps the training command with periodic + final upload of
# outputs (models/, checkpoints/, tensorboard/, logs/, and train_bootstrap.py's
# runs under benchmarks/bootstrap/) to Google Cloud Storage
# when GCS_OUTPUT_URI or Vertex's AIP_MODEL_DIR is set. Arguments after the
# entrypoint are the training command to run; CMD provides a sensible default.
# To bypass the wrapper for debugging, override it: docker run --entrypoint bash ...
ENTRYPOINT ["python3", "scripts/cloud/vertex_train.py"]
CMD ["python3", "main.py", "--mode", "train"]
