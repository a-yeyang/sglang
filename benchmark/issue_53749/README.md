# Reproduce decode KV offload overhead

Check out this benchmark branch from the fork linked in the PR. Use a Linux environment with SGLang's CUDA dependencies, Mooncake Transfer Engine, two visible GPUs, and local Qwen2.5-7B-Instruct weights. The checkout needs baseline commit `8f77620bfa72` in its Git history. Run the command from the checkout root.

```bash
MOONCAKE_PROTOCOL=tcp MC_TCP_ENABLE_CONNECTION_POOL=true SGLANG_HOST_IP=127.0.0.1 \
  python benchmark/issue_53749/repro.py \
  --model-path /path/to/Qwen2.5-7B-Instruct \
  --prefill-gpu 0 --decode-gpu 1 --attention-backend fa3 \
  --max-total-tokens 40000 --memory-fraction 0.5 --hicache-gb 4 \
  --page-size 64 --stride 64 --prompt-tokens 16384 --output-tokens 193 \
  --warmups 1 --repetitions 5 \
  --prefill-arg=--disable-prefill-cuda-graph \
  --decode-arg=--disable-prefill-cuda-graph \
  --prefill-arg=--hicache-write-policy=write_through \
  --output offload-53749.json
```

The command runs one TP1 prefill worker and one TP1 decode worker per revision. It allocates local ports, uses Mooncake TCP for KV transfer, and creates a fresh HiCache file store for each run. It sends matching native `/generate` requests directly to both workers with the same bootstrap room. Each revision gets one warmup and five measured requests with 16,384 synthetic input IDs and 193 greedy output IDs per request. It archives the baseline source from Git and uses the current checkout for the candidate.

Pass `--baseline` and `--candidate` for existing source trees, such as mounts in a container. Pass `--prompt-tokens 24576 --output-tokens 257` for a longer workload. Use `--candidate-first` on a second run to vary the order. Pass worker-specific arguments as `--prefill-arg=--flag` or `--decode-arg=--flag`.

The script writes the requested JSON plus sibling worker logs. The JSON includes per-request output IDs, hashes, cache-hit counts, decode response times, and separate timings for no-op checks and offload submissions. The offload timings cover the Python method. Decode response times cover the instrumented client request pair through receipt of the non-streaming decode response. Storage acknowledgement counts verify that each revision exercised actual offloads and completed the file backups. [Recorded H100 data](h100-results.json) includes the per-request timing samples and the exact revisions used.
