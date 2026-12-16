#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

runtime=experiments/results/raw/stage-01/runtime
locks=(configs/ch3-choice.sha256 configs/ch3-practical.sha256)
for lock in "${locks[@]}"; do
    test "$(git hash-object "$lock")" = "$(git rev-parse "HEAD:$lock")"
done
sha256sum --check --quiet "${locks[@]}"
PYTHONPATH=src python3 scripts/ch3_practical_inputs.py check
test "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" = 580.178.04

exec 9>>"$runtime/gpu-run.lock"
flock -n 9
mkdir -p experiments/results/raw/ch3
output=$(mktemp -d experiments/results/raw/ch3/ch3-choice-XXXXXXXX)
sensor_pid=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$sensor_pid" ]]; then
        kill "$sensor_pid" 2>/dev/null || true
        wait "$sensor_pid" || true
    fi
    printf '%s\n' "$status" >"$output/exit_code.txt"
    TZ=Asia/Taipei date -Iseconds >"$output/end.txt"
    find "$output" -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | \
        xargs -0 sha256sum >"$output/SHA256SUMS"
}
trap finish EXIT

git rev-parse HEAD >"$output/commit.txt"
TZ=Asia/Taipei date -Iseconds >"$output/start.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv >"$output/device.csv"
taskset --pid "$$" >"$output/cpu_affinity.txt"
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw.instant \
    --format=csv -lms 500 >"$output/gpu.csv" &
sensor_pid=$!

command=(timeout -k 15 7200 "$runtime/run_image.sh" vllm /usr/bin/env
    VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
    HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
    VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    TOKENIZERS_PARALLELISM=false PYTHONPATH=/project/src /usr/bin/python3
    /project/scripts/ch3_choice_run.py run "/project/$output")
printf '%q ' "${command[@]}" >"$output/command.txt"
printf '\n' >>"$output/command.txt"
printf '%s\n' "$output"
T1_CUDA_DRIVER_MODE=image-compat "${command[@]}" >"$output/engine.log" 2>&1
PYTHONPATH=src python3 scripts/ch3_choice_run.py audit "$output" >"$output/receipts.json"
