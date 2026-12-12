"""Stage 3: Direct Preference Optimization (DPO) in Pure PyTorch.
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
