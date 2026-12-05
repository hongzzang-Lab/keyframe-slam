#!/usr/bin/env bash
# Download TUM RGB-D fr1 sequences into data/tum/fr1_<name>/ (rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt).
#   bash scripts/get_tum.sh                 # the 5 sequences used in docs/experiments.md (~3.2 GB)
#   bash scripts/get_tum.sh xyz             # only fr1_xyz (~450 MB), enough for the quick experiments
set -euo pipefail
cd "$(dirname "$0")/.."
SEQS=("$@"); [ ${#SEQS[@]} -eq 0 ] && SEQS=(desk room plant teddy xyz)
mkdir -p data/tum
for s in "${SEQS[@]}"; do
  dst="data/tum/fr1_$s"
  if [ -f "$dst/groundtruth.txt" ]; then echo "$dst exists, skip"; continue; fi
  url="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_$s.tgz"
  echo "downloading $url"
  curl -fL --retry 3 "$url" | tar -xz -C data/tum
  mv "data/tum/rgbd_dataset_freiburg1_$s" "$dst"
done
ls data/tum
