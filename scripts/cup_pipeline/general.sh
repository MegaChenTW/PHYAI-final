#!/usr/bin/env bash
# Run a general-environment command with the project's PyAV FFmpeg 7 libraries.
# The wheel uses hashed sonames, whereas TorchCodec resolves the regular major versions.
set -eo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PATH="$VIRTUAL_ENV/bin:$HOME/.local/share/phyai-tools/bin:$PATH"
libs="$VIRTUAL_ENV/lib/python3.11/site-packages/av.libs"
loader="$PWD/outputs/ffmpeg7"
if [[ -d "$libs" ]]; then
    mkdir -p "$loader"
    for lib in "$libs"/lib{avcodec,avdevice,avfilter,avformat,avutil,swresample,swscale}-*.so.*; do
        [[ -e "$lib" ]] || continue
        name=$(basename "$lib" | sed -E 's/-[0-9a-f]+\.so\.([0-9]+).*/.so.\1/')
        [[ -e "$loader/$name" ]] || ln -s "$lib" "$loader/$name"
    done
    export LD_LIBRARY_PATH="$loader:$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 RERUN_ANALYTICS_ENABLED=false
exec "$@"
