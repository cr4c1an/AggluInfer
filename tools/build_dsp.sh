#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash tools/build_dsp.sh SDK_SETUP_ENV [v79]'
    exit 2
fi
sdk_env="$1"
arch="${2:-v79}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$sdk_env"
cd "$repo/third_party/mnn/source/backend/hexagon/htp-ops-lib"
build_cmake android
build_cmake hexagon "DSP_ARCH=$arch" HTP_OPS_PWL_VARIANT=learned8
echo 'DSP/RPC libraries are in the SDK-generated android_Release* and hexagon_Release* directories.'
