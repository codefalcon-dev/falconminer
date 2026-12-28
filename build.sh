#!/bin/sh
set -eu
cd "$(dirname "$0")"
nvcc -std=c++17 -O3 -Xcompiler=-fPIC --shared gpu.cu -o libfalcon.so \
  -gencode 'arch=compute_75,code=[sm_75,compute_75]' \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89
python3 package_release.py linux
