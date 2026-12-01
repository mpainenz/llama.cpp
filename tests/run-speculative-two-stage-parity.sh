#!/usr/bin/env bash
#
# POSIX opt-in runner for tests/test-speculative-two-stage-parity.
# The harness is not built on Windows. Does not commit the model.
#
# Pinned model:
#   URL:    https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf
#   SHA256: 57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf
#
# Reproduction (executor wire, the default):
#   tests/run-speculative-two-stage-parity.sh <test-binary> [model.gguf] [--wire fp16|fp32]
#
# Omit model.gguf to download the pin into a private directory. The script
# deletes only that download. A path you pass is hashed and left in place.
#
# CTest stays off unless cmake is configured with
#   -DLLAMA_SPECULATIVE_TWO_STAGE_PARITY_MODEL=/path/to/Qwen3.5-0.8B-Q4_0.gguf
# Then:
#   ctest --test-dir <build> -R '^test-speculative-two-stage-parity$' --output-on-failure

set -euo pipefail

URL="https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf"
SHA256="57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf"

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <test-binary> [model.gguf] [--wire fp16|fp32]" >&2
    exit 2
fi

bin=$1
shift

model=""
wire=(--wire fp16)
if [[ $# -ge 1 && "$1" != --* ]]; then
    model=$1
    shift
fi
if [[ $# -gt 0 ]]; then
    wire=("$@")
fi

own_dir=""
cleanup() {
    if [[ -n "${own_dir}" ]]; then
        rm -f "${own_dir}/Qwen3.5-0.8B-Q4_0.gguf"
        rmdir "${own_dir}" || true
    fi
}
trap cleanup EXIT

verify() {
    local got
    got=$(sha256sum "$1" | awk '{print $1}')
    if [[ "${got}" != "${SHA256}" ]]; then
        echo "SHA256 mismatch for $1" >&2
        echo "expected ${SHA256}" >&2
        echo "got      ${got}" >&2
        exit 1
    fi
    echo "PINNED_MODEL url=${URL}"
    echo "PINNED_MODEL sha256=${got}"
}

if [[ -z "${model}" ]]; then
    own_dir=$(mktemp -d /tmp/tensorrelay-parity-model-XXXXXX)
    model="${own_dir}/Qwen3.5-0.8B-Q4_0.gguf"
    if [[ -e "${model}" ]]; then
        echo "refusing to overwrite ${model}" >&2
        exit 1
    fi
    curl -fL --retry 3 --retry-delay 2 -o "${model}" "${URL}"
fi

if [[ ! -f "${model}" ]]; then
    echo "model not found: ${model}" >&2
    exit 1
fi
verify "${model}"

echo "REPRO $0 ${bin} ${model} ${wire[*]}"
set +e
"${bin}" "${model}" "${wire[@]}"
rc=$?
set -e
exit "${rc}"
