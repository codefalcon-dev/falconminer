#!/bin/sh
set -eu
cd "$(dirname "$0")"
nvcc -std=c++17 -O3 --maxrregcount=128 -Xcompiler=-fPIC --shared gpu.cu -o libfalcon.so \
  -gencode 'arch=compute_75,code=[sm_75,compute_75]' \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
python3 package_release.py linux
