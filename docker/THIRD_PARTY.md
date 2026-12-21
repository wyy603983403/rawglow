# Third-party software in the RawGlow Docker image

RawGlow itself is MIT licensed (`/app/LICENSE`). The image also contains other
programs under their own licenses. None of them is modified.

## darktable 5.6.2 — GPL-3.0-or-later

Installed in `/opt/darktable` from the official, unmodified AppImage
`Darktable-5.6.2-x86_64.AppImage` (SHA-256
`4b0d1c737a2a18c7d8afb81aa3daaf25930bbe541dda98e6354dabd5c2e4dc36`), which
bundles the libraries darktable needs under their own licenses. RawGlow only
runs `darktable-cli` as a separate program.

Corresponding source code:

- darktable 5.6.2 source: https://github.com/darktable-org/darktable/releases/download/release-5.6.2/darktable-5.6.2.tar.xz
  (SHA-256 `d2da92c670401d350b576431f21e58bee40348e1f5078201a8a1b8c270585834`)
- the AppImage build recipe and all bundled components: https://github.com/darktable-org/darktable/tree/release-5.6.2
  (`.github/workflows/nightly.yml` and `packaging/AppImage/`)

If either link stops working, open an issue in the RawGlow repository and the
maintainers will provide the source for at least three years after the image
was published.

## Other components

- Debian 12 base (python:3.12-slim-bookworm) and Debian packages such as
  ExifTool (`libimage-exiftool-perl`, GPL-1+ or Artistic): sources at
  https://sources.debian.org/
- Python packages (PyTorch, transformers, NumPy, OpenCV, ONNX Runtime, rawpy,
  Pillow, …) from PyPI under their own licenses, listed in each package's
  metadata under `/usr/local/lib/python3.12/site-packages/*.dist-info/`.

Model weights are not part of the image; `rawglow models download` fetches
them from their upstream sources (licenses in the README).
