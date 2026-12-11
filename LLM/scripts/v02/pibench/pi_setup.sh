#!/bin/bash
# Runs ON the Raspberry Pi 4 (Flipper One stand-in): build tools, tshark for the load profile, and the two
# llama.cpp builds the Delphyn app uses (release b13016; NVIDIA's Dory branch for Nano Antarctic).
# Idempotent: finished steps are skipped. Ends with "done setup".
set -euo pipefail
B=b13016                                         # app/manifest.json engine.llama_cpp_build
DORY_REPO=https://github.com/brianchmielNV/llama.cpp
DORY_SHA=ea9494b800d6cf0ddc09f2b6370c8e87f81113ee  # app/manifest.json engine.dory.source.sha
W=~/pibench
mkdir -p $W
# the same SD card moves between boards: each Pi generation gets its own builds (a Pi 5 build won't run on a Pi 4)
M=$(tr -d '\0' </proc/device-tree/model)
case "$M" in *RK3588*) BUILD=build-rk3588 ;; *"Pi 5"*) BUILD=build-pi5 ;; *) BUILD=build ;; esac
echo "[setup] $(tr -d '\0' </proc/device-tree/model), $(nproc) cores, kernel $(uname -r)"

if command -v cmake gcc git tshark sysbench >/dev/null && id -nG | grep -qw wireshark; then
    echo "[setup] apt packages and capture rights already in place"
else  # needs sudo (Raspberry Pi OS trixie asks for the password: run while a sudo ticket is fresh, or set this up by hand)
    echo "[setup] apt packages"
    sudo DEBIAN_FRONTEND=noninteractive apt-get update
    # tshark captures without root for members of the wireshark group (the benchmark's load runs as this user)
    echo "wireshark-common wireshark-common/install-setuid boolean true" | sudo debconf-set-selections
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl tshark sysbench python3
    sudo dpkg-reconfigure -f noninteractive wireshark-common
    sudo usermod -aG wireshark "$USER"
fi

build() {  # $1 = source dir
    cmake -S "$1" -B "$1/$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
          -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
    cmake --build "$1/$BUILD" -j 4 --target llama-bench llama-server 2>&1 | grep -v -E '^\[ *[0-9]+%\] (Building|Linking)' || true
    test -x "$1/$BUILD/bin/llama-bench" && test -x "$1/$BUILD/bin/llama-server"
}

if [ ! -x $W/llama.cpp/$BUILD/bin/llama-server ]; then
    echo "[setup] llama.cpp $B: build in $BUILD (about 30 min on a Pi 4)"
    if [ ! -f $W/llama.cpp/CMakeLists.txt ]; then  # source is shared by the boards' builds: never delete it here
        rm -rf $W/llama.cpp
        git clone -q --depth 1 --branch $B https://github.com/ggml-org/llama.cpp $W/llama.cpp
    fi
    build $W/llama.cpp
fi
echo "[setup] llama.cpp: $($W/llama.cpp/$BUILD/bin/llama-server --version 2>&1 | grep -m1 version)"

if [ ! -x $W/llama.cpp-dory/$BUILD/bin/llama-server ]; then
    echo "[setup] Dory llama.cpp @ ${DORY_SHA:0:8}: build in $BUILD"
    if [ ! -f $W/llama.cpp-dory/CMakeLists.txt ]; then
        rm -rf $W/llama.cpp-dory
        git init -q $W/llama.cpp-dory
        git -C $W/llama.cpp-dory fetch -q --depth 1 $DORY_REPO $DORY_SHA
        git -C $W/llama.cpp-dory checkout -q FETCH_HEAD
    fi
    build $W/llama.cpp-dory
fi
echo "[setup] Dory llama.cpp: $($W/llama.cpp-dory/$BUILD/bin/llama-server --version 2>&1 | grep -m1 version)"
df -h / | tail -1
echo "done setup"
