#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_BIN:-/opt/miniforge3/bin/mamba}"
ENV_NAME="${ENV_NAME:-saverx_env}"
SAVERX_PYTHON="${SAVERX_PYTHON:-/opt/miniforge3/envs/${ENV_NAME}/bin/python}"
H5AD_PYTHON="${H5AD_PYTHON:-/root/miniforge3/bin/python}"

INPUT="${REPO_DIR}/data/stereo-cell/mixed/mixed_maped.h5ad"
OUTPUT_DIR="${REPO_DIR}/results/saverx_mixed_maped"
OUTPUT=""

if (($# > 0)) && [[ "${1}" != --* ]]; then
  INPUT="${1}"
  shift
fi
if (($# > 0)) && [[ "${1}" != --* ]]; then
  OUTPUT_DIR="${1}"
  shift
fi
if (($# > 0)) && [[ "${1}" != --* ]]; then
  OUTPUT="${1}"
  shift
fi
OUTPUT="${OUTPUT:-${OUTPUT_DIR}/mixed_maped_saverx_denoised.rds}"

mkdir -p "${OUTPUT_DIR}"

RETICULATE_PYTHON="${SAVERX_PYTHON}" \
H5AD_PYTHON="${H5AD_PYTHON}" \
"${CONDA_BIN}" run -n "${ENV_NAME}" Rscript "${REPO_DIR}/scripts/run_saverx_h5ad.R" \
  --input "${INPUT}" \
  --output-dir "${OUTPUT_DIR}" \
  --output "${OUTPUT}" \
  --python "${H5AD_PYTHON}" \
  --ncores "${NCORES:-4}" \
  "$@"
