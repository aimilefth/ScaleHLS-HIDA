#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-aimilefth/scale-hls:cpp}"
MOUNTED_DIR="${MOUNTED_DIR:-${PROJECT_DIR}/mounted}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker is not installed or is not on PATH." >&2
  exit 1
fi

mkdir -p "${MOUNTED_DIR}"
MOUNTED_DIR="$(cd -- "${MOUNTED_DIR}" && pwd)"

tty_args=()
if [[ -t 0 && -t 1 ]]; then
  tty_args=(-it)
else
  tty_args=(-i)
fi

docker run \
  --rm \
  --init \
  "${tty_args[@]}" \
  --user "$(id -u):$(id -g)" \
  --env HOME=/mounted \
  --mount "type=bind,source=${MOUNTED_DIR},target=/mounted" \
  --workdir /mounted \
  "${IMAGE}" \
  "$@"