"""Stage 1: Causal Language Modeling Pretraining on Python Functions & Docstrings.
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
    micro_batch_size: int = 8,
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
