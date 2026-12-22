"""LeWM JEPA backbone, compact one-shot context predictor, and lightweight position probes."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import stable_worldmodel as swm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LeWMBackbone:
    """Thin wrapper around released (or adapted) `lewm-tworooms` JEPA world model."""

    def __init__(self, weights_path: str | None = None, name: str = "lewm-tworooms", device: str = "cuda"):
        model = swm.wm.utils.load_pretrained(name)
        if weights_path is not None:
            model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        self.net = model
        self.device = device
        self.history_size = getattr(model.predictor, "num_frames", 3)
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def preprocess(self, frames) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(frames), device=self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        return (x - self._mean) / self._std

    @torch.no_grad()
    def encode(self, frames, batch_size: int = 256) -> torch.Tensor:
        """Encode uint8 frames (N, 224, 224, 3) -> CLS latents (N, 192)."""
        frames = np.asarray(frames)
        outs = []
        for i in range(0, len(frames), batch_size):
            x = self.preprocess(frames[i : i + batch_size])
            h = self.net.encoder(x, interpolate_pos_encoding=True).last_hidden_state
            outs.append(self.net.projector(h[:, 0]))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_with_context(self, frames, batch_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode uint8 frames -> (CLS state z (N, 192), 8x8 pooled patch context C (N, 64, 192))."""
        frames = np.asarray(frames)
        zs, cs = [], []
        for i in range(0, len(frames), batch_size):
            x = self.preprocess(frames[i : i + batch_size])
            h = self.net.encoder(x, interpolate_pos_encoding=True).last_hidden_state
            zs.append(self.net.projector(h[:, 0]))
            patches = h[:, 1:].reshape(len(x), 16, 16, -1).permute(0, 3, 1, 2)
            cs.append(F.avg_pool2d(patches, 2).flatten(2).transpose(1, 2))
        return torch.cat(zs, dim=0), torch.cat(cs, dim=0)

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive latent rollout for standard LeWM planning.

        Args:
            z0: (B, 192) current CLS latent.
            actions: (B, S, T, 10) normalized 5-step action blocks.

        Returns:
            (B, S, 1 + T, 192) imagined latent trajectory (index 0 = z0, -1 = terminal).
        """
        B, S, T, A = actions.shape
        ctx = z0[:, None, None].expand(B, S, 1, -1).reshape(B * S, 1, -1)
        act_emb = self.net.action_encoder(actions.reshape(B * S, T, A).to(ctx.dtype))
        embs = [ctx[:, 0]]
        for t in range(T):
            lo = max(0, 1 + t - self.history_size)
            seq = torch.stack(embs[lo:], dim=1)
            embs.append(self.net.predict(seq, act_emb[:, lo : 1 + t])[:, -1])
        return torch.stack(embs, dim=1).view(B, S, 1 + T, -1)

    @staticmethod
    def goal_cost(z: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        """Sum-of-squares latent L2 cost: z (..., D), zg (B, D) -> (...)."""
        return (z - zg[:, None]).pow(2).sum(dim=-1)


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, cross: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.sa = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross = cross
        if cross:
            self.lnc = nn.LayerNorm(width)
            self.ca = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, kv: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.sa(h, h, h, attn_mask=mask, need_weights=False)[0]
        if self.cross:
            x = x + self.ca(self.lnc(x), kv, kv, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class ContextPredictor(nn.Module):
    """One-shot 5-block causal latent predictor.

    Modes:
      - arm='B0' (context-blind): predicts 5 block-end latents from (z, 5 action blocks).
      - arm='B3' (spatial context): cross-attends to 64 cached patch tokens from the scene image.
    """

    def __init__(self, arm: str = "B3", width: int = 128, depth: int = 3, heads: int = 4, ctx_dim: int = 32, d: int = 192, adim: int = 10, T: int = 5):
        super().__init__()
        self.arm, self.T = arm, T
        self.cross = arm in ("B3", "M")
        self.zin = nn.Linear(d, width)
        self.ain = nn.Linear(adim, width)
        n_tok = 1 + T
        self.pos = nn.Parameter(torch.randn(1, n_tok, width) * 0.02)
        if self.cross:
            self.cproj = nn.Sequential(nn.Linear(d, ctx_dim), nn.GELU(), nn.Linear(ctx_dim, width))
            self.cpos = nn.Parameter(torch.randn(1, 64, width) * 0.02)
        self.blocks = nn.ModuleList([_Block(width, heads, self.cross) for _ in range(depth)])
        self.ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, d)
        self.register_buffer("mask", torch.triu(torch.ones(n_tok, n_tok, dtype=torch.bool), diagonal=1))

    def encode_context(self, C: torch.Tensor | None) -> torch.Tensor | None:
        if not self.cross:
            return None
        return self.cproj(C.float()) + self.cpos

    def forward(self, z: torch.Tensor, actions: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        """z (B, 192), actions (B, 5, 10), ctx (B, 64, W) -> predicted latents (B, 5, 192)."""
        x = torch.cat([self.zin(z.float())[:, None], self.ain(actions.float())], dim=1) + self.pos
        for blk in self.blocks:
            x = blk(x, self.mask, ctx if self.cross else None)
        return self.out(self.ln(x[:, -self.T :]))


def fit_ridge_probe(Z: np.ndarray, pos: np.ndarray, lam: float = 1e-3, device: str = "cuda") -> torch.Tensor:
    """Closed-form linear ridge probe mapping 192-d latents -> 2D agent coordinates."""
    Zf = torch.as_tensor(Z, dtype=torch.float64)
    Pf = torch.as_tensor(pos, dtype=torch.float64)
    A = torch.cat([Zf, torch.ones(len(Zf), 1, dtype=torch.float64)], dim=1)
    W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64), A.T @ Pf)
    return W.float().to(device)


def apply_ridge_probe(z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return torch.cat([z, torch.ones_like(z[..., :1])], dim=-1) @ W


class MLPProbe:
    """Small 2x256 ReLU MLP position probe used for diagnostic physical-error readouts."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, seed: int = 0, steps: int = 3000, device: str = "cuda"):
        self.device = device
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=device)
        Yt = torch.tensor((Y - self.ym) / self.ys, dtype=torch.float32, device=device)
        self.net = nn.Sequential(
            nn.Linear(X.shape[1], 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, Y.shape[1]),
        ).to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        bs = min(4096, len(Xt))
        for _ in range(steps):
            idx = torch.randint(0, len(Xt), (bs,), generator=g).to(device)
            loss = (self.net(Xt[idx]) - Yt[idx]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        self.net.eval()

    @torch.no_grad()
    def __call__(self, X: np.ndarray) -> np.ndarray:
        Xt = torch.tensor((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        return self.net(Xt).cpu().numpy() * self.ys + self.ym
