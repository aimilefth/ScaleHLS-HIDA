# syntax=docker/dockerfile:1

FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG SCALEHLS_REPO=https://github.com/UIUC-ChenLab/ScaleHLS-HIDA.git
ARG SCALEHLS_REF=main
ARG BUILD_TYPE=Release
ARG BUILD_JOBS=16
ARG LINK_JOBS=8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ScaleHLS prerequisites plus the common system libraries needed to build
# LLVM, Clang, MLIR, ScaleHLS, and Polygeist.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      clang \
      cmake \
      git \
      libedit-dev \
      libffi-dev \
      libncurses-dev \
      libxml2-dev \
      libzstd-dev \
      lld \
      ninja-build \
      pkg-config \
      python3 \
      python3-pip \
      python3-pygments \
      python3-yaml \
      python3-venv \
      zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*

# Limit Ninja's total parallelism. The upstream build script invokes Ninja
# directly without a -j option, which can otherwise consume too much memory.
RUN printf '%s\n' \
      '#!/usr/bin/env bash' \
      'exec /usr/bin/ninja -j "${NINJA_JOBS:-4}" "$@"' \
      > /usr/local/bin/ninja \
 && chmod +x /usr/local/bin/ninja

ENV NINJA_JOBS=${BUILD_JOBS}

# The ScaleHLS repository currently declares its Polygeist submodule with an
# SSH URL. Rewrite GitHub SSH URLs to HTTPS so no SSH key is needed at build time.
RUN git config --global url."https://github.com/".insteadOf "git@github.com:" \
 && git config --global --add url."https://github.com/".insteadOf \
      "ssh://git@github.com/"

WORKDIR /opt

# SCALEHLS_REF is expected to be a branch or tag, such as "main".
RUN git clone \
      --branch "${SCALEHLS_REF}" \
      --depth 1 \
      --recurse-submodules \
      --shallow-submodules \
      "${SCALEHLS_REPO}" \
      scalehls-hida \
 && cd /opt/scalehls-hida \
 && git submodule sync --recursive \
 && git submodule update --init --recursive --depth 1

WORKDIR /opt/scalehls-hida

# The upstream script defaults to a Debug build. Use the selected build type,
# disable ScaleHLS Python bindings, and do not install Torch-MLIR/PyTorch.
RUN sed -i \
      "s/-DCMAKE_BUILD_TYPE=DEBUG/-DCMAKE_BUILD_TYPE=${BUILD_TYPE}/g" \
      build-scalehls.sh \
 && ./build-scalehls.sh -p OFF -j "${LINK_JOBS}"

ENV SCALEHLS_ROOT=/opt/scalehls-hida
ENV PATH="${SCALEHLS_ROOT}/build/bin:${SCALEHLS_ROOT}/polygeist/build/bin:${PATH}"

# Fail the image build if the expected C/C++ flow tools were not produced.
RUN command -v scalehls-opt \
 && command -v scalehls-translate \
 && command -v cgeist \
 && command -v polygeist-opt

RUN mkdir -p /mounted && chmod 0777 /mounted

WORKDIR /mounted
CMD ["/bin/bash"]