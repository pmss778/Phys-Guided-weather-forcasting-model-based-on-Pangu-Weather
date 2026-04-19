#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/4] nvidia-smi"
if ! nvidia-smi >/tmp/pangu_nvidia_smi.txt 2>&1; then
  echo "FAIL: nvidia-smi failed"
  cat /tmp/pangu_nvidia_smi.txt
  exit 1
fi
sed -n '1,15p' /tmp/pangu_nvidia_smi.txt

echo
echo "[2/4] env"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-<unset>}"

echo
echo "[3/4] torch cuda check"
python3 - <<'PY'
import torch
print('torch', torch.__version__)
print('torch.version.cuda', torch.version.cuda)
print('cuda_available', torch.cuda.is_available())
print('cuda_device_count', torch.cuda.device_count())
if torch.cuda.is_available():
    print('cuda_device_name_0', torch.cuda.get_device_name(0))
PY

echo
echo "[4/4] CUDA driver API cuInit"
python3 - <<'PY'
import ctypes
lib = ctypes.CDLL('libcuda.so.1')
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuInit.restype = ctypes.c_int
print('cuInit_rc', lib.cuInit(0))
PY

echo
echo "Done. GPU training can proceed only when cuda_available=True and cuInit_rc=0."
