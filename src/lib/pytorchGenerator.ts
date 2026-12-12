import { computeKvCacheMetrics, computeParameterBreakdown, ModelConfig } from './llmMath';
import { generateSyncedReadmeMarkdown } from './mermaidDiagrams';

export interface PyTorchFileSpec {
  filename: string;
  title: string;
  stage: 'Architecture' | 'Tokenizer' | 'Pretrain' | 'SFT' | 'DPO' | 'Inference' | 'Docs';
  summary: string;
  code: string;
}

export function generatePyTorchProject(cfg: ModelConfig): PyTorchFileSpec[] {
  const params = computeParameterBreakdown(cfg);
  const kv = computeKvCacheMetrics(cfg);

  const configPy = `"""Model & Training Configuration for ${cfg.presetName}.
Exact Parameter Count: ${params.totalParams.toLocaleString()} (${(params.totalParams / 1e6).toFixed(2)}M)
KV-Cache (Batch=${cfg.batchSize}, T=${cfg.maxSeqLen}, ${cfg.precisionBytes === 2 ? 'BF16' : 'FP32'}): ${kv.gqaMB.toFixed(2)} MB
"""
from dataclasses import dataclass


@dataclass
class MiniLLMConfig:
    vocab_size: int = ${cfg.vocabSize}
    d_model: int = ${cfg.dModel}
    n_layers: int = ${cfg.nLayers}
    n_heads: int = ${cfg.nHeads}
    n_kv_heads: int = ${cfg.nKvHeads}  # GQA ratio: ${cfg.nHeads / cfg.nKvHeads}:1
    d_ff: int = ${cfg.dFf}             # SwiGLU hidden dim
    max_seq_len: int = ${cfg.maxSeqLen}
    rope_theta: float = ${cfg.ropeTheta.toFixed(1)}
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = ${cfg.tieEmbeddings ? 'True' : 'False'}

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        return self.d_model // self.n_heads


if __name__ == "__main__":
    cfg = MiniLLMConfig()
    print(f"Loaded MiniLLMConfig: d_model={cfg.d_model}, d_head={cfg.d_head}, GQA={cfg.n_heads}Q/{cfg.n_kv_heads}KV")
`;

  const tokenizerPy = `"""Pure Python Byte-Pair Encoding (BPE) Tokenizer for Python Functions & Docstrings.
Zero external dependencies — implements byte-level BPE training, encoding, and decoding.
"""
from collections import Counter
import json
from pathlib import Path


SPECIAL_TOKENS = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|docstring|>": 3,
    "<|code|>": 4,
}


class BytePairTokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self.special_tokens = dict(SPECIAL_TOKENS)
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        offset = len(self.special_tokens)
        self.vocab = {idx: tok.encode("utf-8") for tok, idx in self.special_tokens.items()}
        for b in range(256):
            self.vocab[offset + b] = bytes([b])

    @staticmethod
    def _get_pair_stats(ids: list[int]) -> Counter[tuple[int, int]]:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, corpus: str, target_vocab_size: int = ${cfg.vocabSize}) -> None:
        offset = len(self.special_tokens)
        ids = [offset + b for b in corpus.encode("utf-8")]
        num_merges = target_vocab_size - (offset + 256)

        for step in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            best_pair, freq = stats.most_common(1)[0]
            if freq < 2:
                break
            new_id = offset + 256 + step
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        offset = len(self.special_tokens)
        ids = [offset + b for b in text.encode("utf-8")]
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            best_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        if add_bos:
            ids = [self.special_tokens["<|bos|>"]] + ids
        if add_eos:
            ids = ids + [self.special_tokens["<|eos|>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids if i not in self.special_tokens.values())
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")
`;

  const modelPy = `"""Pure PyTorch Decoder-Only Transformer (${(params.totalParams / 1e6).toFixed(2)}M params).
Implements: RMSNorm, Rotary Positional Embeddings (RoPE), Grouped-Query Attention (GQA),
explicit KV-Cache incremental decoding, and SwiGLU Feed-Forward Network.
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import MiniLLMConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm_x * self.weight


def precompute_rope_freqs(d_head: int, max_seq_len: int, theta: float = ${cfg.ropeTheta.toFixed(1)}) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (T, d_head // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to x of shape (B, n_heads, T, d_head)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head // 2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_head

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.d_head, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Append to KV-Cache when decoding incrementally
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        next_cache = (k, v)

        # Expand KV heads to match Query head groups (zero extra projection params)
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = kv_cache is None and T > 1
        attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        return self.wo(attn_out), next_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, next_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_cache


class MiniLLM(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(cfg.d_head, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        B, T = input_ids.shape
        past_len = 0 if kv_caches is None else kv_caches[0][0].shape[2]
        cos = self.rope_cos[past_len : past_len + T]
        sin = self.rope_sin[past_len : past_len + T]

        x = self.tok_emb(input_ids)
        next_caches = []
        for idx, layer in enumerate(self.layers):
            layer_cache = None if kv_caches is None else kv_caches[idx]
            x, new_cache = layer(x, cos, sin, layer_cache)
            next_caches.append(new_cache)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss, next_caches

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
`;

  const pretrainPy = `"""Stage 1: Causal Language Modeling Pretraining on Python Functions & Docstrings.
Features: Gradient Accumulation, BF16 Autocast, Cosine LR Schedule with Warmup, and Perplexity Tracking.
"""
import math
import torch
from torch.utils.data import DataLoader, TensorDataset
from config import MiniLLMConfig
from model import MiniLLM


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train_pretrain(
    train_tokens: torch.Tensor,
    total_steps: int = 2000,
    micro_batch_size: int = ${cfg.batchSize},
    grad_accum_steps: int = 4,
    max_lr: float = 6e-4,
) -> MiniLLM:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MiniLLMConfig()
    model = MiniLLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    # Chunk flat token stream into (x, y) shifted blocks of length max_seq_len
    n_seqs = (len(train_tokens) - 1) // cfg.max_seq_len
    x_data = train_tokens[: n_seqs * cfg.max_seq_len].view(n_seqs, cfg.max_seq_len)
    y_data = train_tokens[1 : n_seqs * cfg.max_seq_len + 1].view(n_seqs, cfg.max_seq_len)
    loader = DataLoader(TensorDataset(x_data, y_data), batch_size=micro_batch_size, shuffle=True)
    data_iter = iter(loader)

    model.train()
    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, warmup_steps=100, max_lr=max_lr, min_lr=max_lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum_steps):
            try:
                bx, by = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                bx, by = next(data_iter)
            bx, by = bx.to(device), by.to(device)

            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss, _ = model(bx, targets=by)
                scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            accum_loss += loss.item() / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            ppl = math.exp(min(accum_loss, 20.0))
            print(f"step={step:04d} | lr={lr:.2e} | loss={accum_loss:.4f} | ppl={ppl:.2f}")

    torch.save(model.state_dict(), "checkpoints/pretrain_15m.pt")
    return model
`;

  const sftPy = `"""Stage 2: Supervised Fine-Tuning (SFT) with Prompt Loss Masking (-100).
Trains the pretrained model to generate clean Python implementations given a function signature + docstring.
"""
import torch
from config import MiniLLMConfig
from model import MiniLLM
from bpe_tokenizer import BytePairTokenizer


def build_sft_example(
    tok: BytePairTokenizer,
    prompt_docstring: str,
    target_function_body: str,
    max_seq_len: int = ${cfg.maxSeqLen},
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_ids = tok.encode(f"<|docstring|>\\n{prompt_docstring}\\n<|code|>\\n", add_bos=True)
    answer_ids = tok.encode(target_function_body, add_eos=True)

    full_ids = (prompt_ids + answer_ids)[: max_seq_len + 1]
    input_ids = full_ids[:-1]
    labels = full_ids[1:]

    # CRITICAL: Mask prompt tokens with -100 so cross-entropy loss is computed ONLY on generated Python code
    prompt_mask_len = max(0, len(prompt_ids) - 1)
    for idx in range(min(prompt_mask_len, len(labels))):
        labels[idx] = -100

    return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def train_sft_step(model: MiniLLM, optimizer: torch.optim.Optimizer, batch_x: torch.Tensor, batch_y: torch.Tensor) -> float:
    optimizer.zero_grad(set_to_none=True)
    _, loss, _ = model(batch_x, targets=batch_y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())
`;

  const dpoPy = `"""Stage 3: Direct Preference Optimization (DPO) in Pure PyTorch.
Eliminates the separate reward model by reparameterizing the closed-form KL-constrained RLHF objective:
    L_DPO(pi_theta; pi_ref) = -E[ log sigma( beta * (log(pi_theta(y_w)/pi_ref(y_w)) - log(pi_theta(y_l)/pi_ref(y_l))) ) ]
"""
import copy
import torch
import torch.nn.functional as F
from model import MiniLLM


def sequence_log_probs(model: MiniLLM, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute summed log-probabilities over non-masked (-100) completion tokens."""
    logits, _, _ = model(input_ids)
    log_probs = F.log_softmax(logits, dim=-1)
    valid_mask = labels != -100
    safe_labels = labels.clamp(min=0)
    token_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logp * valid_mask).sum(dim=-1)


def dpo_loss_and_metrics(
    policy: MiniLLM,
    ref_model: MiniLLM,
    chosen_ids: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_labels: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    pi_chosen = sequence_log_probs(policy, chosen_ids, chosen_labels)
    pi_rejected = sequence_log_probs(policy, rejected_ids, rejected_labels)

    with torch.no_grad():
        ref_chosen = sequence_log_probs(ref_model, chosen_ids, chosen_labels)
        ref_rejected = sequence_log_probs(ref_model, rejected_ids, rejected_labels)

    # Implicit rewards: r(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x))
    chosen_rewards = beta * (pi_chosen - ref_chosen)
    rejected_rewards = beta * (pi_rejected - ref_rejected)
    margin = chosen_rewards - rejected_rewards

    loss = -F.logsigmoid(margin).mean()
    metrics = {
        "loss": float(loss.item()),
        "reward_margin": float(margin.mean().item()),
        "reward_accuracy": float((margin > 0).float().mean().item()),
    }
    return loss, metrics


def create_frozen_reference(sft_model: MiniLLM) -> MiniLLM:
    ref = copy.deepcopy(sft_model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref
`;

  const generatePy = `"""Autoregressive Decoding & KV-Cache Speedup Benchmark."""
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
`;

  return [
    {
      filename: 'config.py',
      title: 'ModelConfig & Hyperparameters',
      stage: 'Architecture',
      summary: `Dataclass locked to ${(params.totalParams / 1e6).toFixed(2)}M params (${cfg.nLayers}L, d=${cfg.dModel}, ${cfg.nHeads}Q/${cfg.nKvHeads}KV).`,
      code: configPy,
    },
    {
      filename: 'bpe_tokenizer.py',
      title: 'Byte-Pair Encoding Tokenizer',
      stage: 'Tokenizer',
      summary: 'Pure Python byte-level BPE training, merge-table encoding, and Python special tokens.',
      code: tokenizerPy,
    },
    {
      filename: 'model.py',
      title: 'Decoder-Only Transformer (RoPE + GQA + KV-Cache)',
      stage: 'Architecture',
      summary: 'Zero-wrapper PyTorch RMSNorm, RoPE, GQA head expansion, SwiGLU, and explicit KV cache.',
      code: modelPy,
    },
    {
      filename: 'train_pretrain.py',
      title: 'Stage 1: Pretraining Loop',
      stage: 'Pretrain',
      summary: 'Gradient accumulation, BF16 autocast, warmup cosine decay, and perplexity telemetry.',
      code: pretrainPy,
    },
    {
      filename: 'train_sft.py',
      title: 'Stage 2: SFT with Prompt Loss Masking',
      stage: 'SFT',
      summary: 'Formats Python docstring-to-code pairs and masks prompt tokens with ignore_index=-100.',
      code: sftPy,
    },
    {
      filename: 'train_dpo.py',
      title: 'Stage 3: Direct Preference Optimization',
      stage: 'DPO',
      summary: 'Frozen reference policy, log-prob gathering, beta-scaled Bradley-Terry loss & margins.',
      code: dpoPy,
    },
    {
      filename: 'generate.py',
      title: 'KV-Cache Decoding Benchmark',
      stage: 'Inference',
      summary: 'Side-by-side timing harness proving incremental KV-cache decoding speedups.',
      code: generatePy,
    },
    {
      filename: 'README.md',
      title: 'GitHub README with Live Mermaid Diagrams',
      stage: 'Docs',
      summary: 'GitHub-ready documentation with 4 Mermaid diagrams synced to your active model config.',
      code: generateSyncedReadmeMarkdown(cfg),
    },
  ];
}

/** Builds a clean self-unpacking Python setup script that writes all 7 PyTorch modules + README.md locally */
export function buildDownloadableRepoBundle(cfg: ModelConfig): string {
  const files = generatePyTorchProject(cfg);
  const fileDictEntries = files
    .map((f) => `    ${JSON.stringify(f.filename)}: ${JSON.stringify(f.code)},`)
    .join('\n');

  return `#!/usr/bin/env python3
"""Self-unpacking Pure PyTorch Mini-LLM + Alignment Pipeline Repository.
Run: python unpack_mini_llm_repo.py
Creates ./mini_llm_repo/ with all 7 pure PyTorch modules + Mermaid README.md configured for ${cfg.presetName}.
"""
from pathlib import Path

FILES = {
${fileDictEntries}
}

def main() -> None:
    root = Path("mini_llm_repo")
    root.mkdir(exist_ok=True)
    (root / "checkpoints").mkdir(exist_ok=True)
    for name, content in FILES.items():
        (root / name).write_text(content, encoding="utf-8")
        print(f"Wrote {root / name}")
    print("\\nDone! Run: cd mini_llm_repo && python generate.py")

if __name__ == "__main__":
    main()
`;
}
