"""Model & Training Configuration for 15M Python-Nano (Default).
Exact Parameter Count: 15,735,168 (15.74M)
KV-Cache (Batch=8, T=512, BF16): 16.00 MB
"""
from dataclasses import dataclass


@dataclass
class MiniLLMConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2  # GQA ratio: 3:1
    d_ff: int = 1024             # SwiGLU hidden dim
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        return self.d_model // self.n_heads


if __name__ == "__main__":
    cfg = MiniLLMConfig()
    print(f"Loaded MiniLLMConfig: d_model={cfg.d_model}, d_head={cfg.d_head}, GQA={cfg.n_heads}Q/{cfg.n_kv_heads}KV")
