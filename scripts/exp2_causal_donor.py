"""Causal Factorial Context Audit (State vs. Appearance vs. Door Geometry Swaps).

Tests what a spatial-context JEPA predictor (B3) actually reads from the 64 patch tokens
by swapping ONE factor of the context image at a time while holding the dynamic CLS latent z fixed:
  - identity         : (x,     layout_i, color_i)  -> baseline
  - state_only       : (x_d,   layout_i, color_i)  -> does the context path leak the donor's agent state?
  - appearance_only  : (x,     layout_i, color_a)  -> is the model color-invariant?
  - geometry_only    : (x,     layout_g, color_i)  -> does the model genuinely follow the new door layout?

Runs directly on unseen layouts from `data/test_final_63.json` (no cached datasets needed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jepa_plan.env import HELDOUT_PALETTE, TRAIN_PALETTE, WALL_X, VariableTwoRoom, free_position, sample_layout
from jepa_plan.models import ContextPredictor, LeWMBackbone, MLPProbe


def probe_sequences(rng: np.random.Generator, side: int) -> np.ndarray:
    """Four 10-step action sequences directed near/toward the central wall."""
    toward = -side
    return np.stack([
        np.tile([toward, 0.35], (10, 1)),
        np.tile([toward, -0.35], (10, 1)),
        np.clip(rng.normal(0.0, 0.7, size=(10, 2)), -1.0, 1.0),
        np.tile([0.25 * toward, 1.0 if rng.random() < 0.5 else -1.0], (10, 1)),
    ]).astype(np.float32)


def generate_donor_panel(contexts: list[dict], n_roots: int = 128, seed: int = 2026) -> dict:
    """Render factorial context-swap scenes and ground-truth H=5,10 futures on unseen layouts."""
    sim = VariableTwoRoom()
    n_ctx = len(contexts)
    keys = ("src", "state", "app", "geo", "fut_i", "fut_g", "fut_d")
    frames = {k: [] for k in keys}
    acts_list, pos_i, pos_g, pos_d = [], [], [], []

    for r in range(n_roots):
        rng = np.random.default_rng(seed * 1000 + r)
        ci = r % n_ctx
        cg = int(rng.choice([c for c in range(n_ctx) if c != ci]))
        side = -1 if rng.random() < 0.5 else 1
        x = free_position(rng, side)
        x[0] = WALL_X + side * rng.uniform(14.0, 40.0)
        while True:
            xd = free_position(rng, -1 if rng.random() < 0.5 else 1)
            if np.linalg.norm(xd - x) > 40.0:
                break
        k1, k2 = rng.choice(len(HELDOUT_PALETTE), size=2, replace=False)
        ni, na = HELDOUT_PALETTE[int(k1)], HELDOUT_PALETTE[int(k2)]
        seqs = probe_sequences(rng, side)

        for k, (st, c, bg) in zip(("src", "state", "app", "geo"), ((x, ci, ni), (xd, ci, ni), (x, ci, na), (x, cg, ni))):
            sim.reset(contexts[c], bg, st)
            frames[k].append(sim.render())

        p_map = {}
        for k, (st, c, bg) in zip(("fut_i", "fut_g", "fut_d"), ((x, ci, ni), (x, cg, ni), (xd, ci, ni))):
            fr, ps = [], []
            for s in seqs:
                sim.reset(contexts[c], bg, st)
                for step_i, act in enumerate(s):
                    sim.step(act)
                    if step_i in (4, 9):
                        fr.append(sim.render())
                        ps.append(sim.pos)
            frames[k].append(np.stack(fr))
            p_map[k] = np.array(ps).reshape(4, 2, 2)

        acts_list.append(seqs)
        pos_i.append(p_map["fut_i"])
        pos_g.append(p_map["fut_g"])
        pos_d.append(p_map["fut_d"])

    return {
        "frames": {k: (np.stack(v) if i < 4 else np.concatenate(v)) for i, (k, v) in enumerate(frames.items())},
        "acts": np.array(acts_list, dtype=np.float32),
        "pos_i": np.array(pos_i, dtype=np.float64),
        "pos_g": np.array(pos_g, dtype=np.float64),
        "pos_d": np.array(pos_d, dtype=np.float64),
    }


def fit_position_probe(backbone: LeWMBackbone, n_frames: int = 2000, seed: int = 777) -> MLPProbe:
    """Fit a diagnostic 2D position probe on random independent TwoRoom scenes."""
    rng = np.random.default_rng(seed)
    sim = VariableTwoRoom()
    pal = TRAIN_PALETTE + HELDOUT_PALETTE
    frames, positions = [], []
    ctxs = [sample_layout(rng) for _ in range(16)]
    for i in range(n_frames):
        ctx = ctxs[i % len(ctxs)]
        bg = pal[int(rng.integers(len(pal)))]
        side = -1 if rng.random() < 0.5 else 1
        xy = free_position(rng, side)
        sim.reset(ctx, bg, xy)
        frames.append(sim.render())
        positions.append(sim.pos)
    Z = backbone.encode(np.stack(frames)).cpu().numpy()
    return MLPProbe(Z, np.array(positions), seed=0)


def run_panel_for_encoder(
    backbone: LeWMBackbone,
    panel: dict,
    predictors: dict[str, ContextPredictor],
) -> dict:
    n = len(panel["acts"])
    Z, C = {}, {}
    for k, fr in panel["frames"].items():
        z_t, c_t = backbone.encode_with_context(fr)
        Z[k] = z_t.float().cpu().numpy()
        if k in ("src", "state", "app", "geo"):
            C[k] = c_t.half().cpu().numpy()

    fut_z = {k: Z[k].reshape(n, 4, 2, -1) for k in ("fut_i", "fut_g", "fut_d")}
    probe = fit_position_probe(backbone)

    # Instrument check: real-frame readout quality on the panel's true future frames
    real_z = fut_z["fut_i"].reshape(-1, Z["src"].shape[1])
    real_err = np.linalg.norm(probe(real_z) - panel["pos_i"].reshape(-1, 2), axis=1)
    readout_med = float(np.median(real_err))
    readout_p90 = float(np.percentile(real_err, 90))

    acts = torch.zeros(n, 4, 5, 10, device=backbone.device)
    acts[:, :, :2] = torch.tensor(panel["acts"], device=backbone.device).reshape(n, 4, 2, 10)

    conds = {
        "identity": ("src", "src", "fut_i", "pos_i", None),
        "state_only": ("src", "state", "fut_i", "pos_i", "pos_d"),
        "appearance_only": ("src", "app", "fut_i", "pos_i", None),
        "geometry_only": ("src", "geo", "fut_g", "pos_g", "pos_i"),
    }

    out = {"readout_real_median_px": readout_med, "readout_real_p90_px": readout_p90, "models": {}}
    for mname, net in predictors.items():
        mres = {}
        with torch.no_grad():
            for cname, (zk, ck, fk, posk, altk) in conds.items():
                z_in = torch.tensor(Z[zk], device=backbone.device)
                cx = net.encode_context(torch.tensor(C[ck], device=backbone.device))
                preds = torch.stack([net(z_in, acts[:, s], cx)[:, :2] for s in range(4)], dim=1).float().cpu().numpy()

                lat_h10 = ((preds[:, :, 1] - fut_z[fk][:, :, 1]) ** 2).sum(axis=-1)
                dec_h10 = probe(preds[:, :, 1].reshape(-1, preds.shape[-1])).reshape(n, 4, 2)
                err_px = np.linalg.norm(dec_h10 - panel[posk][:, :, 1], axis=-1)

                entry = {
                    "lat_h10": float(lat_h10.mean()),
                    "px_median": float(np.median(err_px)),
                    "px_p90": float(np.percentile(err_px, 90)),
                }

                if cname == "state_only":
                    # Pull f toward donor-state future: 0 = ignores donor state, 1 = follows donor state
                    v = panel["pos_d"][:, :, 1] - panel["pos_i"][:, :, 1]
                    w = dec_h10 - panel["pos_i"][:, :, 1]
                    big = np.linalg.norm(v, axis=-1) > 10.0
                    f = (w * v).sum(-1)[big] / (v * v).sum(-1)[big]
                    entry["donor_state_pull_mean"] = float(f.mean())
                    entry["donor_state_pull_median"] = float(np.median(f))

                if cname == "geometry_only":
                    # Geometry alignment g on trajectories where changing door layout shifts H=10 by >10 px
                    v = panel["pos_g"][:, :, 1] - panel["pos_i"][:, :, 1]
                    w = dec_h10 - panel["pos_i"][:, :, 1]
                    big = np.linalg.norm(v, axis=-1) > 10.0
                    g = (w * v).sum(-1)[big] / (v * v).sum(-1)[big]
                    entry["geom_align_new_mean"] = float(g.mean())
                    entry["geom_align_n"] = int(big.sum())
                    entry["geom_dep_px_median"] = float(np.median(err_px[big]))

                mres[cname] = entry

        base_lat = mres["identity"]["lat_h10"]
        for cname in conds:
            mres[cname]["lat_ratio"] = float(mres[cname]["lat_h10"] / base_lat)
        out["models"][mname] = mres
    return out


def main():
    p = argparse.ArgumentParser(description="Causal factorial donor audit on unseen TwoRoom layouts.")
    p.add_argument("--manifest", default="data/test_final_63.json")
    p.add_argument("--ckpt-root", default="../experiments")
    p.add_argument("--n-roots", type=int, default=128)
    p.add_argument("--out", default="results/exp2_donor_test.json")
    args = p.parse_args()

    ctxs = json.load(open(args.manifest))["contexts"]
    root = Path(args.ckpt_root)
    print(f"Generating factorial donor panel ({args.n_roots} roots x 4 sequences) on {len(ctxs)} unseen layouts...")
    panel = generate_donor_panel(ctxs, n_roots=args.n_roots)

    def load_pred(arm, width, path):
        net = ContextPredictor(arm=arm, width=width, depth=3).cuda().eval()
        net.load_state_dict(torch.load(path, map_location="cuda"))
        return net

    configs = [
        ("frozen_s0", None, {
            "B0": load_pred("B0", 148, root / "v37/models/B0_w148_s0/weights.pt"),
            "B3": load_pred("B3", 128, root / "v37/models/B3_w128_s0/weights.pt"),
        }),
        ("frozen_s1", None, {
            "B0": load_pred("B0", 148, root / "v37/models/B0_w148_s1/weights.pt"),
            "B3": load_pred("B3", 128, root / "v37/models/B3_w128_s1/weights.pt"),
        }),
        ("adapted_s0", str(root / "v38/adapt/s0/weights.pt"), {
            "B0": load_pred("B0", 148, root / "v38/models/B0_w148_s0_es0/weights.pt"),
            "B3": load_pred("B3", 128, root / "v38/models/B3_w128_s0_es0/weights.pt"),
        }),
        ("adapted_s1", str(root / "v38/adapt/s1/weights.pt"), {
            "B0": load_pred("B0", 148, root / "v38/models/B0_w148_s1_es1/weights.pt"),
            "B3": load_pred("B3", 128, root / "v38/models/B3_w128_s1_es1/weights.pt"),
        }),
    ]

    results = {}
    for label, enc_w, preds in configs:
        backbone = LeWMBackbone(enc_w)
        res = run_panel_for_encoder(backbone, panel, preds)
        results[label] = res
        b3 = res["models"]["B3"]
        print(
            f"[{label:10s}] readout={res['readout_real_median_px']:.2f} px | "
            f"B3 state-pull={b3['state_only']['donor_state_pull_mean']:+.2f} "
            f"(p90={b3['state_only']['px_p90']:.1f}px) | "
            f"app-ratio={b3['appearance_only']['lat_ratio']:.2f}x | "
            f"geom-align={b3['geometry_only']['geom_align_new_mean']:.2f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
