#!/usr/bin/env bash
# Run from any directory. Keep downloads and results outside the image.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-gpu}
config=configs/kitti.yaml
target=gpu
case "$mode" in
    cpu) target=cpu ;;
    smoke) config=configs/smoke.yaml ;;
    gpu|download) ;;
    *) echo "Usage: bash scripts/docker.sh [cpu|smoke|gpu|download]" >&2; exit 2 ;;
esac

tag="adaptive-reconstruction:$target"
build=(--target "$target" -t "$tag")
if [[ ${NO_CACHE:-0} == 1 ]]; then
    build+=(--no-cache)
fi
docker build "${build[@]}" .

mkdir -p results
run=(docker run --rm --user "$(id -u):$(id -g)")
outputs=(-v "$PWD/results:/app/results")
if [[ $mode == cpu ]]; then
    exec "${run[@]}" --network none "${outputs[@]}" "$tag"
fi

mkdir -p data/kitti weights
data="$PWD/data/kitti"
setup=all
if [[ -n ${KITTI_ROOT:-} ]]; then
    data=$(cd "$KITTI_ROOT" && pwd -P)
    setup=weights
fi
"${run[@]}" -v "$PWD/weights:/app/weights" -v "$PWD/data:/app/data" \
    "$tag" python -m adaptive.download "$setup" --config "$config"
if [[ $mode == download ]]; then
    exit 0
fi
exec "${run[@]}" --network none --gpus "device=${GPU:-0}" \
    -v "$PWD/weights:/app/weights:ro" -v "$data:/app/data/kitti:ro" "${outputs[@]}" \
    "$tag" python -m adaptive.run --config "$config" --rgb
