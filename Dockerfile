# RawGlow (拾光) — darktable 5.6.2 + ExifTool + the look lane, CPU.
# Build:  docker build -t rawglow .
# Run:    docker run --rm -v "$PWD/raw:/in:ro" -v "$PWD/out:/out" -v "$PWD/models:/models:ro" \
#           rawglow look /in /out --models /models
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.title="RawGlow" \
      org.opencontainers.image.description="Automatic, non-destructive RAW finishing on top of darktable 5.6.2" \
      org.opencontainers.image.source="https://github.com/wyy603983403/rawglow" \
      org.opencontainers.image.licenses="MIT AND GPL-3.0-or-later" \
      org.opencontainers.image.documentation="https://github.com/wyy603983403/rawglow/blob/main/docker/THIRD_PARTY.md"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    RAWGLOW_DARKTABLE_ROOT=/opt/darktable

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libimage-exiftool-perl ca-certificates \
      libgl1 libglib2.0-0 libgomp1 libgtk-3-0 libfribidi0 liblcms2-2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Exact, hash-checked versions of the look lane's dependencies (Python 3.12, x86_64).
COPY requirements/colab-look-cp312.lock requirements/
RUN pip install --require-hashes --no-deps -r requirements/colab-look-cp312.lock \
 && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3" "torchvision<1" \
 && pip install "transformers==4.57.3" "scipy>=1.11,<2"

# darktable 5.6.2: official AppImage, SHA256-verified, extracted without FUSE.
COPY src/rawglow/frontend_install.py /tmp/frontend_install.py
RUN cd /tmp && python -c "from pathlib import Path; import frontend_install as f; \
print(f.install_darktable(Path('$RAWGLOW_DARKTABLE_ROOT'))[0])" \
 && rm /tmp/frontend_install.py \
 && tree="$(find "$RAWGLOW_DARKTABLE_ROOT" -maxdepth 2 -name squashfs-root)" \
 && (LD_LIBRARY_PATH="$tree/usr/lib:$tree/usr/lib/x86_64-linux-gnu:$tree/usr/lib/darktable" \
       ldd "$tree/usr/bin/darktable-cli" "$tree"/usr/lib/darktable/*.so 2>/dev/null \
       | grep "not found" | sort -u || true) \
 && "$(find "$RAWGLOW_DARKTABLE_ROOT" -maxdepth 2 -type f -name darktable-cli)" --version \
 && useradd --create-home --uid 1000 rawglow \
 && chown -R rawglow:rawglow "$RAWGLOW_DARKTABLE_ROOT"

# The look lane records the code commit, so the image carries a clean git checkout.
COPY . /app
RUN git config --system --add safe.directory /app \
 && test -z "$(git -C /app status --porcelain)"

COPY docker/entrypoint.sh /usr/local/bin/rawglow
USER rawglow
ENTRYPOINT ["/usr/local/bin/rawglow"]
CMD ["--help"]
