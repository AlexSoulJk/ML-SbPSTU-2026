FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RESEARCH_TOOL_PROFILE=user \
    FOREST_USER_DATA_DIR=/data/user FOREST_USER_CACHE_DIR=/data/cache \
    FOREST_USER_MODELS_DIR=/resources/models \
    FOREST_USER_HANSEN_DIR=/resources/hansen \
    REMOTECLIP_CHECKPOINT=/resources/checkpoints/RemoteCLIP-ViT-B-32.pt

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app/Scripts/ResearchTool
COPY Scripts/ResearchTool/requirements*.txt ./
# CPU inference is sufficient for the local demo; avoid downloading CUDA wheels.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 60 --retries 5 --upgrade "pip>=25.2" \
    && pip install --timeout 60 --retries 10 --resume-retries 10 -r requirements-user.txt
COPY Scripts/ResearchTool/backend ./backend
COPY Scripts/ResearchTool/frontend ./frontend
RUN useradd --uid 10001 --create-home forest \
    && mkdir -p /data/user /data/cache /resources/models /resources/hansen /resources/checkpoints \
    && chown -R forest:forest /data
USER forest
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
