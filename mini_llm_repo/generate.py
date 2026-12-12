"""Autoregressive Decoding & KV-Cache Speedup Benchmark."""
import time
import torch
from config import MiniLLMConfig
from model import MiniLLM


@torch.no_grad()
def generate_with_kv_cache(model: MiniLLM, prompt_ids: torch.Tensor, max_new_tokens: int = 128) -> torch.Tensor:
    model.eval()
    # 1. Prefill pass processes full prompt once and populates per-layer KV caches
    logits, _, kv_caches = model(prompt_ids)
    next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [prompt_ids, next_tok]

    # 2. Incremental decode passes feed ONLY 1 token per step (O(T) attention instead of O(T^2))
    for _ in range(max_new_tokens - 1):
        logits, _, kv_caches = model(next_tok, kv_caches=kv_caches)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok)

    return torch.cat(generated, dim=1)


@torch.no_grad()
def generate_without_kv_cache(model: MiniLLM, prompt_ids: torch.Tensor, max_new_tokens: int = 128) -> torch.Tensor:
    model.eval()
    seq = prompt_ids
    for _ in range(max_new_tokens):
        logits, _, _ = model(seq)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, next_tok], dim=1)
    return seq


if __name__ == "__main__":
    cfg = MiniLLMConfig()
    model = MiniLLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 32))

    t0 = time.perf_counter()
    _ = generate_without_kv_cache(model, prompt, max_new_tokens=96)
    t_no_cache = time.perf_counter() - t0

    t1 = time.perf_counter()
    _ = generate_with_kv_cache(model, prompt, max_new_tokens=96)
    t_cached = time.perf_counter() - t1

    print(f"No KV-Cache: {t_no_cache:.3f}s | With KV-Cache: {t_cached:.3f}s | Speedup: {t_no_cache / max(t_cached, 1e-6):.2f}x")
