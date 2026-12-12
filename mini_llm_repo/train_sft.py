"""Stage 2: Supervised Fine-Tuning (SFT) with Prompt Loss Masking (-100).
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
    max_seq_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_ids = tok.encode(f"<|docstring|>\n{prompt_docstring}\n<|code|>\n", add_bos=True)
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
