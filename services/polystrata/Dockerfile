# PolyStrata's strata-poly engine (a Strata fork that reads Gemma 4 from its GGUF file), built from source at a
# pinned commit for one GPU architecture. Build: `docker compose build llm-a` with compose/polystrata-text.yaml.
# The CUDA compiler and libraries come from NVIDIA's pinned pip wheels, so no CUDA base image is needed.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

FROM ${PYTHON_IMAGE} AS builder
ARG POLYSTRATA_REPO=https://github.com/simplexai-labs/PolyStrata.git
ARG POLYSTRATA_COMMIT=88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d
ARG CUDA_ARCHITECTURES=86
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates g++ git
RUN python -m venv /opt/cuda && /opt/cuda/bin/pip install --no-cache-dir \
      "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-runtime==13.0.96" "nvidia-cublas==13.0.2.14" \
      "nvidia-cuda-cccl==13.0.85" "nvidia-cuda-nvrtc==13.0.88" "nvidia-nvvm==13.0.88" "nvidia-cuda-crt==13.0.88" \
      "cmake==4.1.*" "ninja==1.13.2"
# the wheels ship versioned libraries only and keep thrust/cub under cccl/: add the names CMake looks for
RUN R=/opt/cuda/lib/python3.12/site-packages/nvidia/cu13 && ln -s $R /opt/cu13 \
 && for l in cudart cublas cublasLt nvrtc nvvm; do v=$(ls $R/lib | grep -E "^lib$l[.]so[.][0-9]+$" | head -1); \
      if [ -n "$v" ] && [ ! -e $R/lib/lib$l.so ]; then ln -s $v $R/lib/lib$l.so; fi; done \
 && for h in thrust cub; do [ -e $R/include/$h ] || ln -s cccl/$h $R/include/$h; done
# the wheels have no driver library to link against; at run time the real libcuda comes from the NVIDIA runtime
COPY make-cuda-stub.sh /tmp/make-cuda-stub.sh
RUN sh /tmp/make-cuda-stub.sh /opt/cu13
RUN git init -q /src && git -C /src fetch -q --depth 1 "$POLYSTRATA_REPO" "$POLYSTRATA_COMMIT" \
 && git -C /src checkout -q FETCH_HEAD && test "$(git -C /src rev-parse HEAD)" = "$POLYSTRATA_COMMIT"
ENV LIBRARY_PATH=/opt/cu13/lib LD_LIBRARY_PATH=/opt/cu13/lib PATH=/opt/cuda/bin:$PATH
RUN cmake -S /src/engine -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
      -DCUDAToolkit_ROOT=/opt/cu13 -DCMAKE_CUDA_COMPILER=/opt/cu13/bin/nvcc \
      -DCUDA_cuda_driver_LIBRARY=/opt/cu13/lib/libcuda.so \
 && cmake --build /build --target strata-poly -j4
RUN mkdir -p /out && cp -L /opt/cu13/lib/libcudart.so.13 /opt/cu13/lib/libcublas.so.13 /opt/cu13/lib/libcublasLt.so.13 /out/

FROM ${PYTHON_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libnuma1
WORKDIR /opt/poly
COPY requirements.txt ./
RUN python -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt
COPY --from=builder /src/engine/third_party ./engine/third_party
COPY --from=builder /src/terminal ./terminal
COPY --from=builder /src/LICENSE ./
COPY --from=builder /build/strata-poly ./bin/strata-poly
COPY --from=builder /out /usr/local/lib/
COPY entrypoint.py ./
RUN ldconfig
ENV HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/opt/poly/.venv/bin/python", "/opt/poly/entrypoint.py"]
