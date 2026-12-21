# RawGlow (拾光) — darktable 5.6.2 + ExifTool + the look lane, CPU.
# Build:  docker build -t rawglow .
# Run:    docker run --rm -v "$PWD/raw:/in:ro" -v "$PWD/out:/out" -v "$PWD/models:/models:ro" \
#           rawglow look /in /out --models /models
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    RAWGLOW_DARKTABLE_ROOT=/opt/darktable

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libimage-exiftool-perl ca-certificates \
      libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Exact, hash-checked versions of the look lane's dependencies (Python 3.12, x86_64).
COPY requirements/colab-look-cp312.lock requirements/
RUN pip install --require-hashes --no-deps -r requirements/colab-look-cp312.lock \
 && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3" \
 && pip install "transformers==4.57.3"

# darktable 5.6.2: official AppImage, SHA256-verified, extracted without FUSE.
COPY src/rawglow/frontend_install.py /tmp/frontend_install.py
RUN cd /tmp && python -c "from pathlib import Path; import frontend_install as f; \
print(f.install_darktable(Path('$RAWGLOW_DARKTABLE_ROOT'))[0])" \
 && rm /tmp/frontend_install.py \
 && "$(find "$RAWGLOW_DARKTABLE_ROOT" -maxdepth 2 -name darktable-cli)" --version

# The look lane records the code commit, so the image carries a clean git checkout.
COPY . /app
RUN git config --system --add safe.directory /app \
 && test -z "$(git -C /app status --porcelain)" \
 && useradd --create-home --uid 1000 rawglow

COPY docker/entrypoint.sh /usr/local/bin/rawglow
USER rawglow
ENTRYPOINT ["/usr/local/bin/rawglow"]
CMD ["--help"]
