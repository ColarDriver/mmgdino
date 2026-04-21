#!/bin/bash
# Recreate external code dependencies for this lightweight training repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MMDET_DIR="${MMDET_DIR:-${REPO_ROOT}/mmdetection}"
MMDET_REPO_URL="${MMDET_REPO_URL:-https://github.com/open-mmlab/mmdetection.git}"
MMDET_COMMIT="${MMDET_COMMIT:-44ebd17b}"
PATCH_FILE="${REPO_ROOT}/patches/mmdetection_local.patch"

if [[ ! -d "${MMDET_DIR}/.git" ]]; then
  echo "[INFO] cloning mmdetection -> ${MMDET_DIR}"
  git clone "${MMDET_REPO_URL}" "${MMDET_DIR}"
fi

echo "[INFO] checkout mmdetection commit ${MMDET_COMMIT}"
git -C "${MMDET_DIR}" fetch --all --tags
git -C "${MMDET_DIR}" checkout "${MMDET_COMMIT}"

if [[ -f "${PATCH_FILE}" ]]; then
  if git -C "${MMDET_DIR}" apply --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "[INFO] applying local patch: ${PATCH_FILE}"
    git -C "${MMDET_DIR}" apply "${PATCH_FILE}"
  elif git -C "${MMDET_DIR}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "[INFO] patch already applied: ${PATCH_FILE}"
  else
    echo "[ERROR] patch cannot be applied cleanly: ${PATCH_FILE}" >&2
    exit 1
  fi
else
  echo "[WARN] patch file not found, skip patching: ${PATCH_FILE}"
fi

echo "[INFO] done."
