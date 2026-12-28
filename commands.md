# Recorded setup and commands

One node, eight Ascend A5 (950DT) NPUs, Linux aarch64, driver 25.6.rc3.1, CANN 9.3.0.P250, Python 3.12.16, torch 2.13.0+cpu, torch-npu 2.13.0.post1+dev20261216, sgl-kernel-npu 2026.11.0.post4, transformers 5.19.0 and aiohttp 3.14.5. Both servers used image ID `sha256:c9d4a63d298face8151d6dfd20f5b23a3ee7443c23edbb109289ea8d5125207f` and imported the checkout first. The accuracy client used a separate Python 3.11 environment.

These are the recorded graph-mode commands with flags expanded and paths parameterized. Container management, safety checks, namespaces and output directories are adapted for publication. Set SGLANG_ROOT to the checkout and MODEL_PATH to a trusted read-only MiniMaxAI/MiniMax-M3-MXFP8 checkpoint. The isolated server container had 64 GiB shared memory, the NPU devices, driver and host HCCL topology mounted, and loopback networking. Use a fresh server for each workload. Run this setup before either launch in Bash.

```bash
export HF_HUB_OFFLINE=1
export ASCEND_USE_FIA=1
export HCCL_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=500
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "${ASCEND_TOOLKIT_HOME}/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
export PYTHONPATH="$SGLANG_ROOT/python":$PYTHONPATH
export LD_PRELOAD=/usr/local/python3.12.16/lib/libpython3.12.so:/usr/local/python3.12.16/lib/python3.12/site-packages/torch/lib/libtorch_python.so
```

## Accuracy server

```bash
exec python -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name MiniMaxAI/MiniMax-M3-MXFP8 \
  --device npu \
  --tp-size 8 \
  --attention-backend ascend \
  --dtype bfloat16 \
  --kv-cache-dtype bf16 \
  --page-size 128 \
  --context-length 16384 \
  --chunked-prefill-size 4096 \
  --language-model-only \
  --trust-remote-code \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --disable-prefill-cuda-graph \
  --decode-log-interval 1 \
  --host 127.0.0.1 \
  --port 30000 \
  --cuda-graph-max-bs-decode 4
```

## Accuracy client

Prepare the dataset and install dependencies in a disposable virtual environment with network access before switching to the server network namespace. The recorded client entered that namespace via nsenter. The sampler edit limits each example to one attempt and disables SDK retries. The generic math prompt used no demonstrations. The client passed thinking=true while the template uses thinking_mode with its adaptive default.

```bash
python -m pip install sgl-eval==0.1.3
sed -i -e 's/max_retries: int = 6/max_retries: int = 1/' \
  -e 's/OpenAI(base_url=/OpenAI(max_retries=0, base_url=/' \
  "$(python -c 'import sgl_eval.sampler as s; print(s.__file__)')"
curl -fsSL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o test.jsonl
python - <<'PY'
import json
import re
with open("test.jsonl") as src, open("gsm8k.jsonl", "w", newline="\n") as dst:
    for row in map(json.loads, src):
        solution, answer = row["answer"].rsplit("#### ", 1)
        print(json.dumps(dict(problem=row["question"], expected_answer=int(answer.replace(",", "")),
                              reference_solution=re.sub(r"<<.*?>>", "", solution))), file=dst)
PY
echo '67e9046d913470477dfb321814d4e3240240a397cfc19c6c610af02dd2cb6456  gsm8k.jsonl' | sha256sum -c -
sgl-eval run gsm8k --from-dataset "gsm8k.jsonl" --base-url http://127.0.0.1:30000/v1 --num-examples 1319 --seed 42 --num-threads 4 --max-tokens 2048 --temperature 1 --top-p 0.95 --thinking --out-dir "gsm8k-results" 2>&1 | tee "gsm8k.log"
```

## Performance server

```bash
exec python -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name MiniMaxAI/MiniMax-M3-MXFP8 \
  --device npu \
  --tp-size 8 \
  --attention-backend ascend \
  --dtype bfloat16 \
  --kv-cache-dtype bf16 \
  --page-size 128 \
  --context-length 69632 \
  --chunked-prefill-size 4096 \
  --language-model-only \
  --trust-remote-code \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --disable-prefill-cuda-graph \
  --random-seed 42 \
  --stream-interval 1 \
  --host 127.0.0.1 \
  --port 30000 \
  --cuda-graph-max-bs-decode 32
```

## Performance client

Use a fresh writable directory with bench.py in the server container. The original wrapper used docker exec for each point. The loop preserves the recorded order, followed by the single cache flush and repeats. Timing and compilation behavior can vary.

```bash
set -e
mkdir results excluded
for point in 0 4 11 8 12 13 1 5 9 2 6 10 3 7
do
    python -u bench.py results "$point"
done
mv results/{01,02,03}.json excluded/
python -c 'import urllib.request; print(urllib.request.urlopen("http://127.0.0.1:30000/flush_cache").read())'
for point in 1 2 3
do
    python -u bench.py results "$point"
done
```
