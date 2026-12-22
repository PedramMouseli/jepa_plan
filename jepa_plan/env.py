"""Clean TwoRoom environment wrappers (standard + variable-geometry + batched GPU sim).

Built on native `stable-worldmodel` `swm/TwoRoom-v1` without modifying simulator physics:
  - 224x224 RGB frames, vertical wall at x = 112 (thickness 10), border margin 14
  - Agent radius 7, speed 5 px/step, actions clamped per-component to [-1, 1]
  - Crossing the wall is allowed when agent y lies within a door span +/- 1.75 px
  - Success = native `terminated` (Euclidean distance to target < 16 px)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
import stable_worldmodel  # noqa: F401  (registers swm/* environments)

# Action normalization stats from `tworoom.h5` (used by released `lewm-tworooms`).
ACTION_MEAN = np.array([0.0030934159554243212, -0.05298253984909538], dtype=np.float64)
ACTION_STD = np.array([0.867547357428919, 0.8686383074906906], dtype=np.float64)

WALL_X = 112.0
HALF_WALL = 5.0
AGENT_R = 7.0
BORDER = 14.0

TRAIN_PALETTE = [
    (255, 255, 255), (230, 230, 210), (210, 230, 250), (250, 220, 220),
    (220, 250, 220), (235, 220, 250), (200, 200, 200), (250, 240, 200),
]
HELDOUT_PALETTE = [
    (180, 210, 240), (240, 200, 160), (200, 240, 240), (225, 205, 235),
]


def norm_action(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw, dtype=np.float64) - ACTION_MEAN) / ACTION_STD


def denorm_action(normed: np.ndarray) -> np.ndarray:
    return np.asarray(normed, dtype=np.float64) * ACTION_STD + ACTION_MEAN


def canonical_layout(ctx: dict) -> tuple[tuple[int, int], ...]:
    """Order-invariant key for deduplicating door layouts."""
    return tuple(sorted(zip(ctx["position"], ctx["size"])))


def sample_layout(rng: np.random.Generator) -> dict:
    """Sample 1-2 doors with half-sizes 9-16 px and centers in [32, 192] (>= 12 px apart)."""
    n_doors = int(rng.integers(1, 3))
    for _ in range(1000):
        sizes = rng.integers(9, 17, n_doors)
        positions = rng.integers(32, 193, n_doors)
        if n_doors == 1 or abs(int(positions[0]) - int(positions[1])) > int(sizes[0]) + int(sizes[1]) + 12:
            return {"number": n_doors, "position": [int(p) for p in positions], "size": [int(s) for s in sizes]}
    raise RuntimeError("Failed to sample valid door layout.")


def free_position(rng: np.random.Generator, side: int) -> np.ndarray:
    """Uniform valid agent position in the left (side < 0) or right (side > 0) room."""
    lo, hi = BORDER + AGENT_R + 1.0, 224.0 - BORDER - AGENT_R - 1.0
    if side < 0:
        x = rng.uniform(lo, WALL_X - HALF_WALL - AGENT_R - 2.0)
    else:
        x = rng.uniform(WALL_X + HALF_WALL + AGENT_R + 2.0, hi)
    return np.array([x, rng.uniform(lo, hi)], dtype=np.float64)


def evaluation_set(manifest=None, n_layouts: int = 63, per_layout: int = 8, seed: int = 2026) -> dict:
    """Load a flat manifest JSON ({contexts, episodes}) or generate a fresh held-out layout set."""
    if manifest is not None:
        import json
        from pathlib import Path
        return json.loads(Path(manifest).read_text())
    rng = np.random.default_rng(seed)
    contexts, seen = [], set()
    while len(contexts) < n_layouts:
        ctx = sample_layout(rng)
        key = canonical_layout(ctx)
        if key not in seen:
            seen.add(key)
            contexts.append(ctx)
    episodes = []
    for ci in range(n_layouts):
        for k in range(per_layout):
            side = -1 if rng.random() < 0.5 else 1
            episodes.append({
                "id": f"gen-{ci:02d}-{k}",
                "ctx": ci,
                "start": free_position(rng, side).tolist(),
                "target": free_position(rng, -side).tolist(),
                "bg": list(HELDOUT_PALETTE[int(rng.integers(len(HELDOUT_PALETTE)))]),
            })
    return {"contexts": contexts, "episodes": episodes}


def expert_action(pos: np.ndarray, target: np.ndarray, ctx: dict, noise: float = 0.0, rng=None) -> np.ndarray:
    """Simple scripted controller: approach nearest door, cross wall, then head to target."""
    same_room = (pos[0] - WALL_X) * (target[0] - WALL_X) > 0
    if same_room:
        waypoint = target
    else:
        doors = np.array(ctx["position"], dtype=np.float64)
        door_y = doors[np.argmin(np.abs(doors - pos[1]) + np.abs(doors - target[1]))]
        side = np.sign(pos[0] - WALL_X)
        if abs(pos[1] - door_y) > 2.0 and abs(pos[0] - WALL_X) > HALF_WALL + AGENT_R + 1.0:
            waypoint = np.array([WALL_X + side * (HALF_WALL + AGENT_R + 4.0), door_y])
        else:
            waypoint = np.array([WALL_X - side * (HALF_WALL + AGENT_R + 6.0), door_y])
    act = np.clip((waypoint - pos) / 5.0, -1.0, 1.0)
    if noise > 0.0 and rng is not None:
        act = np.clip(act + rng.normal(0.0, noise, size=2), -1.0, 1.0)
    return act.astype(np.float32)


class TwoRoomEnv:
    """Standard `swm/TwoRoom-v1` wrapper matching the official LeWM evaluation protocol."""

    def __init__(self, size: int = 224):
        self.env = gym.make("swm/TwoRoom-v1").unwrapped
        self.size = size

    def reset_to(self, start_xy, goal_xy, seed: int = 0):
        self.env.reset(seed=seed)
        self.env._set_state(state=np.array(start_xy, dtype=np.float32, copy=True))
        self.env._set_goal_state(goal_state=np.array(goal_xy, dtype=np.float32, copy=True))

    def step(self, action) -> bool:
        return bool(self.env.step(np.asarray(action, dtype=np.float32))[2])

    @property
    def pos(self) -> np.ndarray:
        return np.asarray(self.env.agent_position.detach().cpu(), dtype=np.float64).reshape(-1)[:2].copy()

    def render(self) -> np.ndarray:
        img = np.asarray(self.env.render())
        if img.shape[0] != self.size:
            img = np.asarray(Image.fromarray(img).resize((self.size, self.size), Image.BILINEAR))
        return img

    def render_at(self, xy) -> np.ndarray:
        img = self.env._render_frame(agent_pos=torch.as_tensor(np.asarray(xy), dtype=torch.float32))
        return img.cpu().numpy().transpose(1, 2, 0)


class VariableTwoRoom:
    """Native `swm/TwoRoom-v1` with custom door geometry and background colors."""

    def __init__(self):
        self.env = gym.make("swm/TwoRoom-v1").unwrapped

    def reset(self, ctx: dict, bg, start_xy, target_xy=None):
        pos = list(ctx["position"]) + [49] * (3 - ctx["number"])
        size = list(ctx["size"]) + [14] * (3 - ctx["number"])
        bg_arr = np.array(bg, dtype=np.uint8)
        vv = {
            "door.number": ctx["number"],
            "door.position": np.array(pos),
            "door.size": np.array(size),
            "background.color": bg_arr,
            "door.color": bg_arr,
        }
        opts = {"variation_values": vv, "state": np.asarray(start_xy, dtype=np.float32)}
        if target_xy is not None:
            opts["target_state"] = np.asarray(target_xy, dtype=np.float32)
        self.env.reset(seed=0, options=opts)
        self.ctx, self.bg = ctx, tuple(bg)

    def step(self, action) -> bool:
        return bool(self.env.step(np.asarray(action, dtype=np.float32))[2])

    @property
    def pos(self) -> np.ndarray:
        return np.asarray(self.env.agent_position.detach().cpu(), dtype=np.float64).reshape(-1)[:2].copy()

    def render(self) -> np.ndarray:
        return np.asarray(self.env.render())

    def render_at(self, xy) -> np.ndarray:
        img = self.env._render_frame(agent_pos=torch.as_tensor(np.asarray(xy), dtype=torch.float32))
        return img.cpu().numpy().transpose(1, 2, 0)


_GRID = torch.arange(224, dtype=torch.float32)
_GY, _GX = torch.meshgrid(_GRID, _GRID, indexing="ij")


class BatchTwoRoom:
    """Exact GPU-batched TwoRoom simulator & renderer (useful for fast oracle diagnostics)."""

    def __init__(self, ctx: dict, bg, device: str = "cuda"):
        self.c = torch.tensor(ctx["position"], dtype=torch.float32, device=device)
        self.s = torch.tensor(ctx["size"], dtype=torch.float32, device=device)
        self.gy, self.gx = _GY.to(device), _GX.to(device)
        stripe = (self.gx >= 107) & (self.gx <= 117)
        span = torch.zeros(224, 224, dtype=torch.bool, device=device)
        for center, half in zip(ctx["position"], ctx["size"]):
            span |= (self.gy >= float(center) - float(half)) & (self.gy <= float(center) + float(half))
        wall = stripe & ~span
        wall[:, 10:14] = True
        wall[:, 210:214] = True
        wall[10:14, :] = True
        wall[210:214, :] = True
        bgc = torch.tensor(bg, dtype=torch.uint8, device=device)
        img = bgc.view(3, 1, 1).expand(3, 224, 224).clone()
        img[:, wall] = 0
        self.base = img

    def in_door(self, y: torch.Tensor) -> torch.Tensor:
        return ((y[:, None] >= self.c - self.s - 1.75) & (y[:, None] <= self.c + self.s + 1.75)).any(dim=1)

    def step(self, pos: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        nxt = pos + torch.clamp(action.float(), -1.0, 1.0) * 5.0
        nxt = torch.stack([nxt[:, 0].clamp(21.0, 203.0), nxt[:, 1].clamp(21.0, 203.0)], dim=1)
        blocked = ~self.in_door(nxt[:, 1])
        started_left = pos[:, 0] < 112.0
        x = nxt[:, 0]
        x = torch.where(started_left & (x > 100.0) & blocked, torch.full_like(x, 99.5), x)
        x = torch.where(~started_left & (x < 124.0) & blocked, torch.full_like(x, 124.5), x)
        return torch.stack([x, nxt[:, 1]], dim=1)

    def render(self, pos: torch.Tensor) -> torch.Tensor:
        dx = self.gx[None] - pos[:, 0, None, None]
        dy = self.gy[None] - pos[:, 1, None, None]
        dot = torch.exp(-(dx * dx + dy * dy) / (2.0 * 7.0 * 7.0))
        dot = (dot / dot.amax(dim=(1, 2), keepdim=True)).clamp(0.0, 1.0)
        out = self.base[None].float() * (1.0 - dot[:, None])
        out[:, 0] += 255.0 * dot
        return out.to(torch.uint8).permute(0, 2, 3, 1)
