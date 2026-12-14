#!/bin/sh
# Write a link-time stand-in for libcuda.so.1 with every function cuda.h declares. Never used at run time.
# usage: make-cuda-stub.sh <toolkit dir>
set -e
root=$1
gcc -E -x c -I"$root/include" "$root/include/cuda.h" | grep -v '^#' | tr '\n' ' ' |
  grep -oE '\bcu[A-Z][A-Za-z0-9_]* *\(' | tr -d ' (' | sort -u |
  sed 's/.*/int &(void) { return 999; }/' > /tmp/cuda-stub.c
gcc -shared -fPIC -fno-builtin -Wl,-soname,libcuda.so.1 -o "$root/lib/libcuda.so" /tmp/cuda-stub.c
