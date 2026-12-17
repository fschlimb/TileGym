# Llama 3 Prefill on Intel XPU

The cuTile path runs from token IDs to BF16 logits without a KV cache or a Hugging Face model forward. It supports aligned, bias-free Llama models with head dimensions of 64 or 128, including Llama 3.2 1B and Llama 3.1 8B.

## Run Prefill

With the Intel XPU runtime initialized, use an environment with PyTorch XPU, the cuTile XPU backend, and the Hugging Face dependencies. Run from the repository root:

```bash
srun --nodes=1 --ntasks=1 --export=ALL env DISABLE_FALLBACK=1 HF_HUB_OFFLINE=1 \
    PYTHONPATH="$PWD/src" "$PWD/.venv/bin/python" "$PWD/modeling/xpu/llama/prefill.py" \
    /path/to/Llama-3.1-8B-Instruct --batch-size 4 --sequence-length 512 --report-logits
```

The [prefill runner](../../../../modeling/xpu/llama/prefill.py) uses token ID 1 by default. For real inputs, pass `--prompt-file` with one prompt per batch row, each at least `--sequence-length` tokens long. Use `--logits-to-keep N` to return only the final `N` positions; `0` returns all positions.

The runner supplies a shared additive causal mask by default. The kernel always enforces causality, and an explicit mask must contain `-inf` above the diagonal. Use `--no-attention-mask` to skip allocating the dense mask when implicit causality is sufficient.

## Verify Results

`--report-logits` reports drift against eager Hugging Face XPU. Use `--verify` to require finite logits within `atol=rtol=0.02`, or `--reference cpu` to select eager CPU math SDPA. To verify against saved Lighthouse logits instead, use `--lighthouse-logits PATH --verify` with matching inputs and output positions.

The [patched generation runner](../../../../modeling/xpu/llama/generate_patched.py) uses Hugging Face's KV cache and replaces selected ops with cuTile-XPU kernels. It runs a checkpoint-free smoke test by default.
