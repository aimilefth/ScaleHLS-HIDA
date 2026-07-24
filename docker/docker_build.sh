#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Save both stdout and stderr while still displaying them in the terminal.
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/build_${TIMESTAMP}.log}"
mkdir -p "$(dirname -- "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

report_result() {
  local status=$?
  trap - EXIT

  echo
  if [[ "${status}" -eq 0 ]]; then
    echo "Build completed successfully."
  else
    echo "Build failed with exit status ${status}." >&2
  fi
  echo "Build log: ${LOG_FILE}"

  exit "${status}"
}
trap report_result EXIT

# Docker image repository names must be lowercase.
IMAGE="${IMAGE:-aimilefth/scale-hls:cpp}"
SCALEHLS_REF="${SCALEHLS_REF:-main}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
BUILD_JOBS="${BUILD_JOBS:-16}"
LINK_JOBS="${LINK_JOBS:-8}"
PUSH="${PUSH:-1}"
DOCKER_PROGRESS="${DOCKER_PROGRESS:-plain}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker is not installed or is not on PATH." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Error: the Docker daemon is not available." >&2
  exit 1
fi

echo "Log file:       ${LOG_FILE}"
echo "Image:          ${IMAGE}"
echo "ScaleHLS ref:   ${SCALEHLS_REF}"
echo "Build type:     ${BUILD_TYPE}"
echo "Build jobs:     ${BUILD_JOBS}"
echo "Link jobs:      ${LINK_JOBS}"
echo "Docker output:  ${DOCKER_PROGRESS}"
echo

docker build \
  --pull \
  --progress "${DOCKER_PROGRESS}" \
  --build-arg "SCALEHLS_REF=${SCALEHLS_REF}" \
  --build-arg "BUILD_TYPE=${BUILD_TYPE}" \
  --build-arg "BUILD_JOBS=${BUILD_JOBS}" \
  --build-arg "LINK_JOBS=${LINK_JOBS}" \
  --tag "${IMAGE}" \
  "${SCRIPT_DIR}"

if [[ "${PUSH}" == "1" ]]; then
  echo
  echo "Pushing ${IMAGE}"
  docker push "${IMAGE}"
else
  echo
  echo "PUSH=${PUSH}; image was built locally but not pushed."
fi