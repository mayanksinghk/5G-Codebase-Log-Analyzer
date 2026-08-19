# Base Image Layer
FROM python:3.12-slim

# Optimization Layer
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Working Directory Layer
WORKDIR /app

# Install minimal OS dependencies for compilation and networking
# Combined into a single RUN block to reduce image layers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Dependency Resolution Layer (Cached)
COPY requirements.txt .

# 1. Install uv globally
RUN pip install uv

# 2. Use BuildKit cache mount 
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt

# Application Source Layer (Changes frequently)
COPY src/ ./src/

# Network Expose Layer
EXPOSE 8000

# Execution Entrypoint Layer
CMD ["uvicorn", "src.api:App", "--host", "0.0.0.0", "--port", "8000"]
