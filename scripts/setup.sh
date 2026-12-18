#!/usr/bin/env bash
# Download the OCR fonts into ./third_party (not stored in git).
# usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models third_party/fonts

# OCR fonts (OFL-1.1); Noto Sans Mongolian comes from the OS (apt install fonts-noto-core)
[ -d third_party/fonts/Mongolian-Hudum-Fonts-Archive ] || \
  git clone --depth 1 https://github.com/Open-Typography-Foundation/Mongolian-Hudum-Fonts-Archive \
    third_party/fonts/Mongolian-Hudum-Fonts-Archive
echo "setup done"
