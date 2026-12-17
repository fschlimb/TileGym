# Llama 3 Prefill on Intel XPU

The cuTile path runs from token IDs to BF16 logits without a KV cache or a Hugging Face model forward. It supports aligned, bias-free Llama models with head dimensions of 64 or 128, including Llama 3.2 1B and Llama 3.1 8B.

## Run Prefill

Initialize the Intel runtime and use an environment with PyTorch XPU, the cuTile XPU backend, Transformers, and TileGym:

```python
import cuda.tile as ct
import torch
from transformers import LlamaForCausalLM

from tilegym.transformers.llama_prefill_xpu import LlamaPrefill

ct.set_backend("xpu")
model = LlamaForCausalLM.from_pretrained(
    "/path/to/Llama-3.1-8B-Instruct", dtype=torch.bfloat16, local_files_only=True
).eval().to("xpu:0")
input_ids = torch.ones((1, 512), dtype=torch.long, device="xpu:0")
prefill = LlamaPrefill(model, input_ids, logits_to_keep=1)
logits = prefill()
```

Pass a batch of unpadded token IDs. `logits_to_keep=0` returns all positions. Prefill enforces causality without a mask. An optional `attention_mask` must be a shared BF16 additive mask with `-inf` above the diagonal.

## Patched Generation

To use selected cuTile-XPU kernels with Hugging Face generation, apply the patch before constructing the model:

```python
import cuda.tile as ct

from tilegym.transformers.monkey_patch import apply_tilegym_kernel_to_llama

ct.set_backend("xpu")
apply_tilegym_kernel_to_llama(use_cutile=True, attn=False)
```

Load the BF16 model on XPU and call `model.generate(...)`. Hugging Face still handles attention and the KV cache. The patch replaces RMSNorm, the SwiGLU activation, and RoPE; patched RoPE requires 128-wide heads.
