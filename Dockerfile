FROM nvidia/cuda:13.2.1-base-ubuntu24.04

# Install Python (Ubuntu 24.04 ships Python 3.12) and headless libs for opencv-python.
# NVIDIA publishes no newer 13.2.x image, so the base's own OS packages are as
# old as its build (April 2026) and no Dependabot bump will refresh them:
# `apt-get upgrade` brings in Ubuntu's security fixes (openssl, glibc, ...) on
# every build instead. The NVIDIA packages the base installs are held first,
# because NVIDIA's apt repository carries newer ones (a later cuda-compat driver
# set, CUDA 13.5's config packages) that would otherwise ride along; the CUDA
# 13.2 runtime and cuda-compat-13-2 move only with the FROM line, so update
# these names when bumping it.
RUN export DEBIAN_FRONTEND=noninteractive \
    && apt-get update \
    && apt-mark hold \
        cuda-compat-13-2 \
        cuda-cudart-13-2 \
        cuda-keyring \
        cuda-toolkit-13-2-config-common \
        cuda-toolkit-13-config-common \
        cuda-toolkit-config-common \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Everything is installed into a virtual environment, not the system Python.
# Ubuntu's own pip and setuptools are Debian packages without a RECORD file,
# so pip cannot upgrade them in place ("Cannot uninstall pip 24.0, RECORD file
# not found. Hint: The package was installed by debian."); the venv's pip is
# pip-installed and upgrades normally. With /opt/venv/bin first on PATH,
# `python3` and `pip3` below, in ENTRYPOINT / CMD and in the commands
# submit_vertex_job.sh passes all resolve to the venv.
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Pre-install PyTorch from PyPI in its own layer for Docker build caching.
# On Linux, PyPI torch>=2.15 bundles CUDA 13.2 + cuDNN 9 wheels, matching the
# CUDA 13.2 base image (which provides cuda-compat-13-2 for older Vertex AI
# drivers) without duplicating system cuDNN/math libraries or pulling the stale
# setuptools/filelock versions mirrored on download.pytorch.org/whl.
RUN pip3 install --no-cache-dir --upgrade pip "setuptools>=84.1.0" "filelock>=4.3.0" \
    && pip3 install --no-cache-dir "torch>=2.15.0"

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
# entrypoint are the training command to run. CMD is the default: the starter
# curriculum (one stage, at most 500k steps, 1M with its retry), whose run
# directory under benchmarks/bootstrap/ the entrypoint syncs. Keep it equal to
# _default_command() in vertex_train.py and the default in submit_vertex_job.sh
# (tests/test_training_dockerfile.py compares the three).
# To bypass the wrapper for debugging, override it: docker run --entrypoint bash ...
ENTRYPOINT ["python3", "scripts/cloud/vertex_train.py"]
CMD ["python3", "scripts/train/train_bootstrap.py", "--config", "configs/ppo/maskable_ppo.yaml"]
