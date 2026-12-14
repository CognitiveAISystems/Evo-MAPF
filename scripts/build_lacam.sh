#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
revision=f664ae816c7f926606c2b22eef2cb8d92878acf3
archive_root="hmagat-$revision"
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
training="$staging/training"
evaluation="$staging/evaluation"

echo "Fetching the pinned LaCAM3 integration and evaluation scenario generator"
curl --fail --silent --show-error --location \
    "https://codeload.github.com/proroklab/hmagat/tar.gz/$revision" \
    --output "$staging/hmagat.tar.gz"
mkdir -p "$training" "$evaluation"
tar -xzf "$staging/hmagat.tar.gz" -C "$evaluation" --strip-components=1 \
    "$archive_root/grid_config_generator.py" \
    "$archive_root/lacam/CMakeLists.txt" \
    "$archive_root/lacam/main.cpp" \
    "$archive_root/lacam/lacam3"

cp -R "$evaluation/lacam" "$training/lacam"
cp "$root/LC-MAPF/lacam/"{CMakeLists.txt,main.cpp} "$training/lacam/"
git -C "$training" apply "$root/scripts/lacam_patches/training.patch"
git -C "$evaluation" apply "$root/scripts/lacam_patches/evaluation.patch"

for variant in "$training" "$evaluation"; do
    cmake -S "$variant/lacam" -B "$variant/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$variant/build" --parallel "${BUILD_JOBS:-$(nproc)}"
done

evaluation_deps="$root/scripts/benchmark/.deps"
mkdir -p "$evaluation_deps"
cp "$training/build/liblacam.so" "$root/LC-MAPF/lacam/liblacam.so"
cp "$evaluation/build/liblacam.so" "$evaluation/grid_config_generator.py" "$evaluation_deps/"
echo "Built the training and evaluation LaCAM3 libraries"
