#!/bin/sh
# Downloads the 24 Kodak test photos (768x512) used by the benchmarks.
cd "$(dirname "$0")/.." || exit 1   # run from anywhere: files go to the repository root
mkdir -p kodak
for i in $(seq -w 1 24); do
  curl -sS -m 90 -o kodak/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png
done
