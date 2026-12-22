"""Clean, readable iCEM planner (Pinneri et al., 2020) batched on GPU.

Supports both vanilla CEM (noise_beta=0, keep_frac=0, momentum=0, select='mean')
and full iCEM (colored noise, elite carry-over, momentum, action clipping, best return).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class PlannerConfig:
    num_samples: int = 128
    n_iters: int = 5
    topk: int = 16
    horizon: int = 5       # number of 5-step action blocks
    action_dim: int = 10   # 5 primitive steps x 2D (or 2D for piecewise-constant blocks)
    var_scale: float = 1.0


def colored_noise(eps: torch.Tensor, beta: float) -> torch.Tensor:
    """Power-law (1/f^beta) temporally correlated Gaussian noise along the 2D trajectory."""
    shape = eps.shape
    n_steps = shape[-2] * shape[-1] // 2
    x = eps.reshape(*shape[:-2], n_steps, 2).transpose(-1, -2)
    freqs = torch.fft.rfftfreq(n_steps, device=eps.device)
    freqs[0] = freqs[1]
    y = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * freqs.pow(-beta / 2.0), n=n_steps, dim=-1)
    y = y / y.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return y.transpose(-1, -2).reshape(shape)


@torch.no_grad()
def icem(
    cost_fn,
    batch_size: int,
    cfg: PlannerConfig,
    gen: torch.Generator,
    device: str = "cuda",
    select: str = "best",
    noise_beta: float = 2.0,
    keep_frac: float = 0.3,
    momentum: float = 0.1,
    clip: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched iCEM.

    Args:
        cost_fn: Callable taking candidates (B, S, T, A) -> costs (B, S).
        batch_size: Number of environments planned in parallel.
        cfg: PlannerConfig with sample budget, iterations, topk, horizon, action_dim.
        gen: CUDA torch.Generator for reproducible sampling.
        select: 'best' returns lowest-cost evaluated candidate; 'mean' returns final elite mean.
        clip: Optional (lo, hi) bounds broadcastable to (T, A).

    Returns:
        (actions (B, T, A), best_or_elite_cost (B,))
    """
    T, A, S, K = cfg.horizon, cfg.action_dim, cfg.num_samples, cfg.topk
    mean = torch.zeros(batch_size, T, A, device=device)
    std = cfg.var_scale * torch.ones(batch_size, T, A, device=device)
    bidx = torch.arange(batch_size, device=device)[:, None]

    best_act = None
    best_cost = None
    elites = None
    elite_vals = None

    for it in range(cfg.n_iters):
        cand = torch.randn(batch_size, S, T, A, generator=gen, device=device)
        if noise_beta > 0.0:
            cand = colored_noise(cand, noise_beta)
        cand = cand * std[:, None] + mean[:, None]
        cand[:, 0] = mean
        if clip is not None:
            cand = torch.maximum(torch.minimum(cand, clip[1]), clip[0])

        costs = cost_fn(cand)

        pool_c, pool_v = cand, costs
        if keep_frac > 0.0 and it > 0:
            n_keep = max(1, int(round(keep_frac * K)))
            pool_c = torch.cat([cand, elites[:, :n_keep]], dim=1)
            pool_v = torch.cat([costs, elite_vals[:, :n_keep]], dim=1)

        elite_vals, inds = torch.topk(pool_v, K, dim=1, largest=False)
        elites = pool_c[bidx, inds]

        if select == "best":
            if best_act is None:
                best_act, best_cost = elites[:, 0].clone(), elite_vals[:, 0].clone()
            else:
                better = elite_vals[:, 0] < best_cost
                best_act = torch.where(better[:, None, None], elites[:, 0], best_act)
                best_cost = torch.where(better, elite_vals[:, 0], best_cost)

        m_new = elites.mean(dim=1)
        s_new = elites.std(dim=1, correction=0)
        if momentum > 0.0 and it > 0:
            mean = momentum * mean + (1.0 - momentum) * m_new
            std = momentum * std + (1.0 - momentum) * s_new
        else:
            mean, std = m_new, s_new

    if select == "best":
        return best_act, best_cost
    return mean, elite_vals.mean(dim=1)
