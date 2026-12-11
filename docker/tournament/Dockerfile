# Dockerfile for Reinforce Tactics Tournament Runner
# This is a lightweight container for running bot tournaments (no GPU required)

FROM python:3.13-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Pre-install the heavy dependencies in their own layers so source-only
# changes don't invalidate the download cache. CPU-only torch keeps the
# image lightweight (tournaments need no GPU). Upgrade setuptools and filelock
# from PyPI afterwards since PyTorch's index mirrors older versions.
RUN pip3 install --no-cache-dir --upgrade pip "setuptools>=84.1.0" \
    && pip3 install --no-cache-dir "torch>=2.11.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --no-cache-dir --upgrade "filelock>=4.3.0"

# Remaining base dependencies of the package (without GUI packages)
RUN pip3 install --no-cache-dir \
    gymnasium \
    stable-baselines3 \
    sb3-contrib \
    numpy \
    pandas \
    tensorboard \
    PyYAML \
    tqdm \
    rich

# LLM provider SDKs and Google Cloud Storage for GCS upload support
RUN pip3 install --no-cache-dir \
    openai \
    "anthropic>=0.87.0" \
    google-genai \
    google-cloud-storage

# Copy the game code
COPY . .

# Install the game package (dependencies above already satisfy its
# requirements; the extras make the LLM/GCS support explicit)
RUN pip3 install --no-cache-dir -e ".[llm,cloud]"

# Create output directories and run as a non-root user (UID 1000)
RUN mkdir -p /app/output/results /app/output/conversations /app/output/replays /app/config \
    && useradd --uid 1000 --create-home --shell /bin/bash appuser

# Copy the tournament runner script
COPY docker/tournament/run_tournament.py /app/run_tournament.py
RUN chown -R appuser:appuser /app

USER appuser

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default config location
ENV TOURNAMENT_CONFIG=/app/config/config.json

# Entry point
ENTRYPOINT ["python3", "/app/run_tournament.py"]
CMD ["--config", "/app/config/config.json"]
