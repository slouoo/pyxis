"""Token-clipped, sequence-averaged GRPO with group gradient accumulation."""
import math
import torch

def update_group(policy, optimizer, trajectories, advantages, clip_epsilon=0.2, kl_beta=0.02):
    if not trajectories or len(trajectories) != len(advantages):
        raise ValueError("One advantage is required per trajectory")
    if any(t.source != "direct_policy" or t.policy_version != policy.version for t in trajectories):
        raise ValueError("Training requires freshly sampled current-policy trajectories")
    optimizer.zero_grad(set_to_none=True)
    stats = {"loss": 0.0, "kl": 0.0, "clip_fraction": 0.0, "old_logprob_max_error": 0.0}
    n = len(trajectories)
    for trajectory, advantage in zip(trajectories, advantages):
        new = policy.logprobs(trajectory.tokens, trajectory.prefix_length)
        old = torch.tensor(trajectory.old_logprobs, device=new.device)
        ref = torch.tensor(trajectory.reference_logprobs, device=new.device)
        if new.shape != old.shape or new.shape != ref.shape:
            raise ValueError("Token probability lengths differ")
        error = float((new.detach()-old).abs().max())
        stats["old_logprob_max_error"] = max(stats["old_logprob_max_error"], error)
        # We make exactly one update per fresh group. Before it, ratios must be ~1.
        if error > 0.01:
            raise RuntimeError("Behavior probability mismatch; refusing an invalid policy update")
        ratio = (new-old).exp()
        clipped = ratio.clamp(1-clip_epsilon, 1+clip_epsilon)
        policy_loss = -torch.minimum(ratio * float(advantage), clipped * float(advantage))
        delta = ref-new
        kl = torch.expm1(delta)-delta
        loss = (policy_loss + kl_beta * kl).mean() / n
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite policy loss")
        loss.backward()
        stats["loss"] += float(loss.detach())
        stats["kl"] += float(kl.detach().mean()) / n
        stats["clip_fraction"] += float(((ratio.detach()-1).abs() > clip_epsilon).float().mean()) / n
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
    if not math.isfinite(float(grad_norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("Non-finite gradient")
    optimizer.step()
    policy.version += 1
    stats["gradient_norm"] = float(grad_norm)
    return stats
