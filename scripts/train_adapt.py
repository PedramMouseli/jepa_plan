"""Minimal, self-contained training script for Variable-Geometry TwoRoom.

Reproduces both steps of Part 2 from scratch (no external datasets needed):
  1. Matched encoder adaptation using LeWM's own recipe:
       next-embedding MSE + 0.09 * SIGReg, with mild per-window color jitter.
  2. One-shot 5-block latent predictor training:
       B0 (context-blind, width 148) or B3 (spatial patch cross-attention, width 128).

Example (quick smoke run or full training):
  python scripts/train_adapt.py --stage adapt --steps 15000 --seed 0 --out checkpoints/adapt_s0
  python scripts/train_adapt.py --stage predictor --arm B3 --enc checkpoints/adapt_s0/weights.pt --steps 20000 --out checkpoints/B3_s0
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import stable_worldmodel as swm

from jepa_plan.env import (
    ACTION_MEAN,
    ACTION_STD,
    TRAIN_PALETTE,
    VariableTwoRoom,
    expert_action,
    free_position,
    sample_layout,
)
from jepa_plan.models import ContextPredictor, LeWMBackbone

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class SIGReg(torch.nn.Module):
    """Minimal Epps-Pulley isotropic Gaussian regularizer used in LeWorldModel (Maes et al., 2026)."""

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
        self.num_proj = num_proj

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        # proj: (T, B, D)
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype)
        A = A / A.norm(p=2, dim=0, keepdim=True).clamp_min(1e-6)
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        stat = (err @ self.weights) * proj.size(-2)
        return stat.mean()


def collect_trajectories(n_layouts: int = 64, traj_per_layout: int = 32, horizon: int = 50, seed: int = 3701):
    """Collect a small mixture of scripted and noisy exploratory trajectories on random layouts."""
    rng = np.random.default_rng(seed)
    layouts = [sample_layout(rng) for _ in range(n_layouts)]
    sim = VariableTwoRoom()
    frames, acts = [], []
    for ctx in layouts:
        for k in range(traj_per_layout):
            bg = TRAIN_PALETTE[int(rng.integers(len(TRAIN_PALETTE)))]
            side = -1 if rng.random() < 0.5 else 1
            x0, tgt = free_position(rng, side), free_position(rng, -side)
            sim.reset(ctx, bg, x0, tgt)
            ep_f, ep_a = [sim.render()], []
            use_expert = (k % 2 == 0)
            a = rng.uniform(-1, 1, size=2)
            for _ in range(horizon):
                if use_expert:
                    a = expert_action(sim.pos, tgt, ctx, noise=0.25, rng=rng)
                else:
                    a = np.clip(0.8 * a + 0.4 * rng.normal(size=2), -1.0, 1.0).astype(np.float32)
                sim.step(a)
                ep_f.append(sim.render())
                ep_a.append(a)
            frames.append(np.stack(ep_f))
            acts.append(np.stack(ep_a))
    return np.stack(frames), np.stack(acts)  # (N, H+1, 224, 224, 3), (N, H, 2)


def train_encoder_adaptation(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"

    print(f"Collecting {args.n_layouts} layouts x {args.traj_per_layout} trajectories...")
    frames_np, acts_np = collect_trajectories(args.n_layouts, args.traj_per_layout, seed=args.data_seed)
    frames = torch.from_numpy(frames_np).to(dev)
    acts = torch.tensor((acts_np - ACTION_MEAN) / ACTION_STD, dtype=torch.float32, device=dev)
    acts = torch.cat([acts, torch.zeros(len(acts), 5, 2, device=dev)], dim=1)

    model = swm.wm.utils.load_pretrained("lewm-tworooms").to(dev).train()
    model.interpolate_pos_encoding = True
    sigreg = SIGReg(17, 1024).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    warm = max(1, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm)))
    )
    mean, std = IMAGENET_MEAN.to(dev), IMAGENET_STD.to(dev)
    k4 = torch.arange(0, 20, 5, device=dev)
    k20 = torch.arange(20, device=dev)

    for step in range(1, args.steps + 1):
        idx = torch.as_tensor(rng.integers(0, len(frames), args.batch), device=dev)
        t0 = torch.as_tensor(rng.integers(0, frames.shape[1] - 20, args.batch), device=dev)
        x = frames[idx[:, None], t0[:, None] + k4].permute(0, 1, 4, 2, 3).float().div_(255.0)
        gain = torch.empty(args.batch, 1, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
        offset = torch.empty(args.batch, 1, 3, 1, 1, device=dev).uniform_(-0.04, 0.04)
        x = ((x * gain + offset).clamp_(0, 1).flatten(0, 1) - mean) / std
        x = x.view(args.batch, 4, 3, 224, 224)
        ac = acts[idx[:, None], t0[:, None] + k20].reshape(args.batch, 4, 10)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc_out = model.encode({"pixels": x, "action": ac})
            emb, act_emb = enc_out["emb"], enc_out["act_emb"]
            pred = model.predict(emb[:, :3], act_emb[:, :3])
            loss_pred = (pred - emb[:, 1:]).pow(2).mean()
            loss_sig = sigreg(emb.transpose(0, 1))
            loss = loss_pred + 0.09 * loss_sig

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            print(f"[adapt step {step:5d}/{args.steps}] pred={loss_pred.item():.4f} sigreg={loss_sig.item():.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "weights.pt")
    print(f"Saved adapted encoder -> {out / 'weights.pt'}")


def train_predictor(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"

    print(f"Collecting & encoding {args.n_layouts} layouts x {args.traj_per_layout} trajectories...")
    frames_np, acts_np = collect_trajectories(args.n_layouts, args.traj_per_layout, seed=args.data_seed)
    backbone = LeWMBackbone(args.enc or None, device=dev)
    N, L = frames_np.shape[:2]
    z_flat, c_flat = backbone.encode_with_context(frames_np.reshape(-1, 224, 224, 3))
    Z = z_flat.view(N, L, 192).half().to(dev)
    C = c_flat.view(N, L, 64, 192).half().to(dev)
    A = torch.tensor(acts_np, dtype=torch.float32, device=dev)

    width = 148 if args.arm == "B0" else 128
    net = ContextPredictor(arm=args.arm, width=width, depth=3).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    k25 = torch.arange(25, device=dev)
    k5 = torch.arange(5, 30, 5, device=dev)

    for step in range(1, args.steps + 1):
        tr = torch.as_tensor(rng.integers(0, N, args.batch), device=dev)
        t = torch.as_tensor(rng.integers(0, L - 25, args.batch), device=dev)
        z0, c0 = Z[tr, t], C[tr, t]
        acts = A[tr[:, None], t[:, None] + k25].reshape(args.batch, 5, 10)
        tgt = Z[tr[:, None], t[:, None] + k5].float()
        ctx = net.encode_context(c0)
        loss = (net(z0, acts, ctx) - tgt).pow(2).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            print(f"[{args.arm} step {step:5d}/{args.steps}] mse={loss.item():.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "weights.pt")
    print(f"Saved predictor -> {out / 'weights.pt'}")


def main():
    p = argparse.ArgumentParser(description="Train matched LeWM encoder adaptation and one-shot B0/B3 predictors.")
    p.add_argument("--stage", choices=["adapt", "predictor"], required=True)
    p.add_argument("--arm", choices=["B0", "B3"], default="B3")
    p.add_argument("--enc", default="", help="Path to adapted encoder weights.pt (empty = frozen released weights)")
    p.add_argument("--n-layouts", type=int, default=64)
    p.add_argument("--traj-per-layout", type=int, default=32)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=3701)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.stage == "adapt":
        train_encoder_adaptation(args)
    else:
        train_predictor(args)


if __name__ == "__main__":
    main()
