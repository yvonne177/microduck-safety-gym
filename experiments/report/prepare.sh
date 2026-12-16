#!/usr/bin/env bash
# Pinned, isolated Python and simulator assets for a clean Linux reproduction.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python --no-deps -r requirements.txt
mkdir -p assets/{robot,bam,archive,v8}
fetch_asset() {
    dst="$1"
    src="$2"
    expected="$3"
    if [ ! -e "$dst" ]; then
        curl --retry 2 --location --fail --silent --show-error -o "$dst.part" "$src"
        echo "$expected  $dst.part" | sha256sum --check
        mv "$dst.part" "$dst"
    fi
    echo "$expected  $dst" | sha256sum --check
}
fetch_asset assets/robot.tar.gz https://codeload.github.com/pollen-robotics/microduck_rl/tar.gz/bae39f5900b318f7e87fc485c30a31213cfa14eb f1c5fc4c160a531e17f9d8ee1a8ef018faf4738cd3730a1a7ae3262dea3214f7
fetch_asset assets/bam.tar.gz https://codeload.github.com/Rhoban/bam/tar.gz/62bd8ce12154340be97e06f7f41a0ca8f116d967 71e3b7f3a791c9577b934cb13154509892341b0006414d922fca0ace53cb8371
fetch_asset assets/archive/velstand.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/236d1835b03ac7b45d962efbf2fe3a6940206112/velstand.onnx ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a
fetch_asset assets/v8/velstand.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448/velstand.onnx 2fc7f8ee6acd7d0d3f66a99927b5d5a56589aeed02ec714de329b252d5ccf492
tar -xzf assets/robot.tar.gz --strip-components=1 -C assets/robot
tar -xzf assets/bam.tar.gz --strip-components=1 -C assets/bam
