#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-mnist}"
mkdir -p "$DIR"

echo "Downloading MNIST into: $DIR"

have_cmd() { command -v "$1" >/dev/null 2>&1; }

dl() {
  local url="$1" out="$2"
  if have_cmd curl; then
    curl -L --fail -o "$out" "$url"
  elif have_cmd wget; then
    wget -O "$out" "$url"
  else
    echo "Error: need curl or wget to download $url" >&2
    return 1
  fi
}

BASES=(
  "https://storage.googleapis.com/cvdf-datasets/mnist"
  "http://yann.lecun.com/exdb/mnist"
)

FILES=(
  "train-images-idx3-ubyte.gz"
  "train-labels-idx1-ubyte.gz"
  "t10k-images-idx3-ubyte.gz"
  "t10k-labels-idx1-ubyte.gz"
)

for f in "${FILES[@]}"; do
  out="$DIR/$f"
  ok=0
  for b in "${BASES[@]}"; do
    url="$b/$f"
    echo "Fetching $url ..."
    if dl "$url" "$out"; then ok=1; break; fi
  done
  if [[ "$ok" -ne 1 ]]; then
    echo "Failed to download $f from all mirrors" >&2
    exit 1
  fi
  echo "Decompressing $out"
  gunzip -f "$out"
done

echo "MNIST download complete."

