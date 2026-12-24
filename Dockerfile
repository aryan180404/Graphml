# The model is not in the image. Mount a bundle folder at /bundle when you start it:
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts/bundle:/bundle:ro" fraudgraph
# Only mount a bundle you made yourself: loading a saved model can run code.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FRAUDGRAPH_BUNDLE=/bundle
WORKDIR /app

# The processor-only build of PyTorch is much smaller than the default one.
# Library versions are the ones that trained the model. The service refuses a mismatch.
COPY pyproject.toml requirements-lock.txt ./
RUN pip install "$(grep '^torch==' requirements-lock.txt)" --index-url https://download.pytorch.org/whl/cpu
RUN pip install -r requirements-lock.txt
COPY src ./src
RUN pip install --no-deps .
COPY public ./public
# PyTorch wants a cache folder, and this user has no home folder.
ENV FRAUDGRAPH_PAGE=/app/public TORCHINDUCTOR_CACHE_DIR=/tmp/torch

RUN useradd --system --no-create-home service
USER service

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "--factory", "fraudgraph.service.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
