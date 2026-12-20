# syntax=docker/dockerfile:1.7
#
# CPU inference image for the prosopo REST API.
#
#   docker build -t prosopo:latest .
#   docker run --rm -p 8000:8000 \
#     -v "$PWD/outputs/<run>/checkpoints:/models:ro" \
#     -e PROSOPO_CHECKPOINT=/models/best.ckpt \
#     prosopo:latest
#
# The checkpoint is never baked into the image; mount it read-only and point
# PROSOPO_CHECKPOINT at it.

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.6

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------- builder ----
FROM python:${PYTHON_VERSION}-slim AS builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv

WORKDIR /build
RUN uv venv "$VIRTUAL_ENV"

# Dependencies first, for layer caching. Versions come from uv.lock; the
# CUDA-only packages are dropped and torch/torchvision are fetched at the same
# locked versions from the PyTorch CPU index (several GB smaller).
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --extra serve --no-dev --no-emit-project \
        --no-hashes --no-annotate --no-header \
      | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/requirements.txt \
    && uv pip install --torch-backend cpu -r /tmp/requirements.txt

# Then the package itself (non-editable). Only pyproject/README/src are copied:
# the repo's .gitignore must not reach the build, because hatchling honours it.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps . \
    && "$VIRTUAL_ENV/bin/python" -c "import prosopo.data, prosopo.serve.api, torch; \
assert torch.version.cuda is None, 'expected CPU-only torch'"

# Bake the YuNet face detector into the image so the container needs no network
# at start-up. Best effort: without it the API falls back to the Haar cascade.
RUN mkdir -p /opt/prosopo-cache \
    && (PROSOPO_CACHE=/opt/prosopo-cache "$VIRTUAL_ENV/bin/python" -c \
        "from prosopo.data.face import _ensure_yunet; _ensure_yunet()" \
        || echo "WARNING: YuNet download failed; image will fall back to Haar cascade")

# ---------------------------------------------------------------- runtime ----
FROM python:${PYTHON_VERSION}-slim AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/prosopo-cache /opt/prosopo-cache

ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PROSOPO_CACHE=/opt/prosopo-cache \
    PROSOPO_CHECKPOINT=/models/model.ckpt

WORKDIR /home/app
USER app
VOLUME ["/models"]
EXPOSE 8000

# /health answers 200 while loading too, so check the body, not just the code.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import json, sys, urllib.request as u; r = u.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if json.load(r).get('status') == 'ok' else 1)"

CMD ["uvicorn", "prosopo.serve.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
