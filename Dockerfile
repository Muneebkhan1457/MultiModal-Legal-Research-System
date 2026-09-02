# =====================================================================
# Backend Dockerfile: Legal RAG MultiModal System
# Python 3.11 slim base image
# =====================================================================
FROM python:3.11-slim

# Set runtime environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies required by PyMuPDF, Pillow/OpenCV, and curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# NOTE: The BGE reranker model (BAAI/bge-reranker-base) will download its weights (~1.1GB)
# from HuggingFace on first query execution. In Docker, mount a volume to /root/.cache/huggingface
# to persist weights across container restarts and avoid re-downloading.

# Copy application source code and baseline structure
COPY src/ ./src/
COPY data/ ./data/
COPY langchain_community_shim.py ./langchain_community_shim.py

# Expose backend API port
EXPOSE 8000

# Health check against API documents endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/documents || exit 1

# Launch production server via Uvicorn
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
