"""Experiment 2: Representation Transfer, Spatial Context & Zero-Latency Summed MPC Cost.

Evaluates compact JEPA control on unseen TwoRoom door layouts and held-out background colors
using piecewise-constant 5-block iCEM (128 samples x 5 iters, top-16, replan every 5 steps,
80-step budget).

Compares the full progression across unseen layouts:
  1. Frozen encoder + context-blind predictor (B0, terminal cost)
  2. Frozen encoder + spatial-context predictor (B3, terminal cost)
  3. Adapted encoder + context-blind predictor (B0, terminal cost)
  4. Adapted encoder + spatial-context predictor (B3, terminal cost)
  5. Adapted encoder + context-blind predictor (B0, 5-block summed cost)
  6. Adapted encoder + spatial-context predictor (B3, 5-block summed cost)

All CIs are layout-clustered 95% bootstraps (episodes nested within unseen layouts).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jepa_plan.env import WALL_X, VariableTwoRoom
from jepa_plan.models import ContextPredictor, LeWMBackbone
from jepa_plan.planner import PlannerConfig, icem
from jepa_plan.stats import cluster_bootstrap_ci, fmt_pct


def evaluate_model(
    backbone: LeWMBackbone,
    predictor: ContextPredictor,
    contexts: list[dict],
    episodes: list[dict],
    cost_agg: str,
    planner_seed: int,
    n_limit: int = 0,
) -> dict:
    """Closed-loop evaluation over all episodes in a manifest."""
    eps = episodes[: n_limit or None]
    cfg = PlannerConfig(num_samples=128, n_iters=5, topk=16, horizon=5, action_dim=2)
    clip = (
        -torch.ones(5, 2, device=backbone.device),
        torch.ones(5, 2, device=backbone.device),
    )
    sim = VariableTwoRoom()

    successes, t_succs, ctx_ids, fail_modes, decision_ms = [], [], [], [], []
    for ep_idx, ep in enumerate(eps):
        ctx = contexts[ep["ctx"]]
        sim.reset(ctx, tuple(ep["bg"]), ep["start"], ep["target"])
        zg = backbone.encode(sim.render_at(ep["target"])[None])[0]
        start_side = np.sign(ep["start"][0] - WALL_X)

        ok, t_hit, buf = False, -1, []
        for t in range(80):
            if t % 5 == 0:
                z, C = backbone.encode_with_context(sim.render()[None])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    cx = predictor.encode_context(C)

                    def cost_fn(cand):
                        # Expand 5 piecewise-constant 2D blocks -> (B, S, 5, 10)
                        c_exp = cand.repeat_interleave(5, dim=-2).reshape(*cand.shape[:-2], 5, 10)
                        n_cand = c_exp.shape[1]
                        cx_exp = None if cx is None else cx.expand(n_cand, -1, -1)
                        z_pred = predictor(z.expand(n_cand, -1), c_exp[0], cx_exp)
                        if cost_agg == "terminal":
                            d = (z_pred[:, -1].float() - zg).pow(2).sum(dim=-1)
                        else:
                            d = (z_pred.float() - zg).pow(2).sum(dim=-1).sum(dim=-1)
                        return d[None]

                    gen = torch.Generator(device=backbone.device).manual_seed(
                        (planner_seed * 1_000_003 + ep_idx) * 4096 + t // 5
                    )
                    act_blocks, _ = icem(
                        cost_fn, 1, cfg, gen,
                        device=backbone.device, select="best",
                        noise_beta=2.0, keep_frac=0.3, momentum=0.1, clip=clip,
                    )
                torch.cuda.synchronize()
                decision_ms.append(1e3 * (time.perf_counter() - t0))
                # Repeat the first block's 2D action across the 5 committed steps.
                first_block = act_blocks[0, 0].cpu().numpy()
                buf = [first_block] * 5

            hit = sim.step(buf.pop(0))
            if hit:
                ok, t_hit = True, t + 1
                break

        successes.append(float(ok))
        t_succs.append(t_hit)
        ctx_ids.append(ep["ctx"])
        if ok:
            fail_modes.append("success")
        elif np.sign(sim.pos[0] - WALL_X) == start_side:
            fail_modes.append("start_room")
        else:
            fail_modes.append("target_room_no_arrive")

    succ_arr = np.array(successes)
    hit_steps = [t for t in t_succs if t > 0]
    return {
        "success": succ_arr,
        "ctx": np.array(ctx_ids),
        "t_succ_median": float(np.median(hit_steps)) if hit_steps else -1.0,
        "frac_start_room_fail": float(np.mean([m == "start_room" for m in fail_modes])),
        "frac_target_room_fail": float(np.mean([m == "target_room_no_arrive" for m in fail_modes])),
        "ms_median": float(np.median(decision_ms)),
    }


def load_predictor(arm: str, width: int, weights_path: str, device: str = "cuda") -> ContextPredictor:
    net = ContextPredictor(arm=arm, width=width, depth=3).to(device).eval()
    net.load_state_dict(torch.load(weights_path, map_location=device))
    return net


def main():
    p = argparse.ArgumentParser(description="Experiment 2: Adaptation + Summed-Cost MPC on unseen TwoRoom layouts.")
    p.add_argument("--manifest", default="data/test_final_63.json")
    p.add_argument("--ckpt-root", default="../experiments", help="Root containing v37/models and v38/{adapt,models}")
    p.add_argument("--planner-seeds", default="0,1")
    p.add_argument("--n-limit", type=int, default=0, help="Optional cap on episodes for quick smoke tests")
    p.add_argument("--out", default="results/exp2_final_test.json")
    args = p.parse_args()

    man = json.load(open(args.manifest))
    ctxs, eps = man["contexts"], man["episodes"]
    pseeds = [int(s) for s in args.planner_seeds.split(",")]
    root = Path(args.ckpt_root)

    # Load encoders once (frozen + adapted seeds s0, s1)
    encoders = {
        "frozen": LeWMBackbone(None),
        "s0": LeWMBackbone(str(root / "v38/adapt/s0/weights.pt")),
        "s1": LeWMBackbone(str(root / "v38/adapt/s1/weights.pt")),
    }

    arms = [
        ("frozen_B0_terminal", "B0", 148, "terminal", [
            ("frozen", str(root / "v37/models/B0_w148_s0/weights.pt")),
            ("frozen", str(root / "v37/models/B0_w148_s1/weights.pt")),
        ]),
        ("frozen_B3_terminal", "B3", 128, "terminal", [
            ("frozen", str(root / "v37/models/B3_w128_s0/weights.pt")),
            ("frozen", str(root / "v37/models/B3_w128_s1/weights.pt")),
        ]),
        ("adapted_B0_terminal", "B0", 148, "terminal", [
            ("s0", str(root / "v38/models/B0_w148_s0_es0/weights.pt")),
            ("s1", str(root / "v38/models/B0_w148_s1_es1/weights.pt")),
        ]),
        ("adapted_B3_terminal", "B3", 128, "terminal", [
            ("s0", str(root / "v38/models/B3_w128_s0_es0/weights.pt")),
            ("s1", str(root / "v38/models/B3_w128_s1_es1/weights.pt")),
        ]),
        ("adapted_B0_summed", "B0", 148, "sum", [
            ("s0", str(root / "v38/models/B0_w148_s0_es0/weights.pt")),
            ("s1", str(root / "v38/models/B0_w148_s1_es1/weights.pt")),
        ]),
        ("adapted_B3_summed", "B3", 128, "sum", [
            ("s0", str(root / "v38/models/B3_w128_s0_es0/weights.pt")),
            ("s1", str(root / "v38/models/B3_w128_s1_es1/weights.pt")),
        ]),
    ]

    results = {}
    ep_scores = {}
    ctx_ref = None

    for name, arm_code, width, agg, realizations in arms:
        real_scores, real_summaries = [], []
        t_meds, ms_meds, f_start, f_targ = [], [], [], []
        for r_idx, (enc_key, wpath) in enumerate(realizations):
            net = load_predictor(arm_code, width, wpath)
            seed_scores = []
            for ps in pseeds:
                out = evaluate_model(encoders[enc_key], net, ctxs, eps, agg, ps, args.n_limit)
                seed_scores.append(out["success"])
                ctx_ref = out["ctx"]
                t_meds.append(out["t_succ_median"])
                ms_meds.append(out["ms_median"])
                f_start.append(out["frac_start_room_fail"])
                f_targ.append(out["frac_target_room_fail"])
            r_avg = np.mean(seed_scores, axis=0)
            rm, rlo, rhi = cluster_bootstrap_ci(r_avg, ctx_ref)
            real_scores.append(r_avg)
            real_summaries.append({"realization": r_idx, "mean": rm, "ci95": [rlo, rhi], "ep_success": [float(x) for x in r_avg]})

        pooled = np.mean(real_scores, axis=0)
        ep_scores[name] = pooled
        m, lo, hi = cluster_bootstrap_ci(pooled, ctx_ref)
        results[name] = {
            "mean": m,
            "ci95": [lo, hi],
            "per_realization": real_summaries,
            "t_succ_median": float(np.mean(t_meds)),
            "ms_median": float(np.mean(ms_meds)),
            "frac_start_room_fail": float(np.mean(f_start)),
            "frac_target_room_fail": float(np.mean(f_targ)),
            "ep_success": [float(x) for x in pooled],
        }
        print(
            f"[{name:21s}] {fmt_pct(m, lo, hi)} | "
            f"t_succ={np.mean(t_meds):.1f} | targ_room_fail={100*np.mean(f_targ):.1f}% | "
            f"lat={np.mean(ms_meds):.2f} ms"
        )

    def pair_diff(a, b):
        m, lo, hi = cluster_bootstrap_ci(ep_scores[a] - ep_scores[b], ctx_ref)
        return {"diff": m, "ci95": [lo, hi]}

    contrasts = {
        "adapt_gain_B0": pair_diff("adapted_B0_terminal", "frozen_B0_terminal"),
        "adapt_gain_B3": pair_diff("adapted_B3_terminal", "frozen_B3_terminal"),
        "context_gain_frozen": pair_diff("frozen_B3_terminal", "frozen_B0_terminal"),
        "context_gain_adapted_terminal": pair_diff("adapted_B3_terminal", "adapted_B0_terminal"),
        "context_gain_adapted_summed": pair_diff("adapted_B3_summed", "adapted_B0_summed"),
        "summed_gain_B0": pair_diff("adapted_B0_summed", "adapted_B0_terminal"),
        "summed_gain_B3": pair_diff("adapted_B3_summed", "adapted_B3_terminal"),
        "total_gain_B3_vs_frozen": pair_diff("adapted_B3_summed", "frozen_B3_terminal"),
    }
    print("\n--- Paired Contrasts (Layout-Cluster Bootstrap) ---")
    for k, v in contrasts.items():
        print(f"  {k:32s}: {fmt_pct(v['diff'], v['ci95'][0], v['ci95'][1], signed=True)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": args.manifest,
        "n_layouts": int(len(np.unique(ctx_ref))),
        "n_episodes": int(len(ctx_ref)),
        "planner_seeds": pseeds,
        "arms": results,
        "contrasts": contrasts,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
