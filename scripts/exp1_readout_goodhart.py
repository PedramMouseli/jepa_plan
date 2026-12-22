"""Compare latent, position and combined costs at two iCEM budgets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jepa_plan.env import TwoRoomEnv, denorm_action, norm_action
from jepa_plan.models import LeWMBackbone, apply_ridge_probe, fit_ridge_probe
from jepa_plan.planner import PlannerConfig, icem
from jepa_plan.stats import bootstrap_ci, fmt_pct


def load_episodes_from_h5(h5_path: str, n_eval: int, offset: int, seed: int = 2026):
    """Sample strictly held-out episodes from `tworoom.h5` (disjoint from seeds 42 and 43)."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(h5_path, "r") as f:
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        step = f["step_idx"][:]
        ep_len = np.zeros(ep.max() + 1, dtype=np.int64)
        np.maximum.at(ep_len, ep, step + 1)

        ok = np.nonzero(ep_len > offset)[0]
        # Exclude episodes touched by earlier dev seeds (42, 43) on either offset 100 or 25.
        used = set()
        for prev_off in (25, 100):
            ok_prev = np.nonzero(ep_len > prev_off)[0]
            for prev_sd in (42, 43):
                used |= set(
                    np.random.default_rng(prev_sd)
                    .choice(ok_prev, size=min(200, len(ok_prev)), replace=False)
                    .tolist()
                )

        avail = np.array([e for e in ok if e not in used])
        chosen_eps = np.random.default_rng(seed).choice(
            avail, size=min(n_eval, len(avail)), replace=False
        )
        first_row = {int(e): int(r) for r, e in zip(np.nonzero(step == 0)[0], ep[step == 0])}
        if len(chosen_eps) != n_eval:
            raise ValueError("Too few eligible episodes for --n-eval")
        rows = np.sort([first_row[int(e)] for e in chosen_eps])
        goal_rows = rows + offset
        if not (np.array_equal(ep[rows], ep[goal_rows]) and np.all(step[goal_rows] == offset)):
            raise ValueError("Expected contiguous episodes starting at step zero")

        def read_rows(key, idx):
            uniq, inv = np.unique(idx, return_inverse=True)
            return f[key][uniq][inv]

        starts = read_rows("pos_agent", rows).astype(np.float64)
        goals = read_rows("pos_agent", goal_rows).astype(np.float64)
        frame0 = read_rows("pixels", rows)
        goal_frames = read_rows("pixels", goal_rows)
        return starts, goals, frame0, goal_frames, ep[rows]


def fit_probe_from_h5(
    model: LeWMBackbone, h5_path: str, exclude_eps: set[int], n_fit: int = 400, seed: int = 2026
):
    """Fit a linear 192->2 position probe on frames from episodes disjoint from evaluation."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(h5_path, "r") as f:
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        cap = min(400_000, len(ep))
        rng = np.random.default_rng(seed + 17)
        cand = rng.choice(cap, size=n_fit * 3, replace=False)
        rows = np.sort([r for r in cand if int(ep[r]) not in exclude_eps][:n_fit])
        frames = f["pixels"][rows]
        pos = f["pos_agent"][rows].astype(np.float64)
    Z = model.encode(frames).cpu().numpy()
    W = fit_ridge_probe(Z, pos, lam=1e-3, device=model.device)
    pred = (
        apply_ridge_probe(torch.tensor(Z, dtype=torch.float32, device=model.device), W)
        .cpu()
        .numpy()
    )
    med_err = float(np.median(np.linalg.norm(pred - pos, axis=1)))
    return W, med_err


def sample_synthetic_episodes(n_eval: int, offset: int, seed: int = 2026):
    """Generate valid start/goal pairs by rolling out random policies."""
    sim = TwoRoomEnv()
    rng = np.random.default_rng(seed + offset)
    starts, goals, frame0, goal_frames = [], [], [], []
    for _ in range(n_eval):
        sim.env.reset(seed=int(rng.integers(0, 1_000_000)))
        s0 = sim.pos
        f0 = sim.render()
        # Correlated random walk of `offset` steps to produce a guaranteed reachable goal.
        a = rng.uniform(-1, 1, size=2)
        for _ in range(offset):
            a = np.clip(0.85 * a + 0.35 * rng.normal(size=2), -1.0, 1.0)
            sim.step(a)
        starts.append(s0)
        goals.append(sim.pos)
        frame0.append(f0)
        goal_frames.append(sim.render())
    return np.array(starts), np.array(goals), np.stack(frame0), np.stack(goal_frames)


def fit_probe_synthetic(model: LeWMBackbone, n_fit: int = 400, seed: int = 2026):
    """Fit a linear 192->2 position probe directly from simulator frames (no HDF5 needed)."""
    sim = TwoRoomEnv()
    rng = np.random.default_rng(seed + 99)
    frames, pos = [], []
    sim.env.reset(seed=0)
    for _ in range(n_fit):
        side = -1 if rng.random() < 0.5 else 1
        x = rng.uniform(22.0, 98.0) if side < 0 else rng.uniform(126.0, 202.0)
        xy = np.array([x, rng.uniform(22.0, 202.0)], dtype=np.float32)
        frames.append(sim.render_at(xy))
        pos.append(xy)
    Z = model.encode(np.stack(frames)).cpu().numpy()
    pos = np.array(pos, dtype=np.float64)
    W = fit_ridge_probe(Z, pos, lam=1e-3, device=model.device)
    pred = (
        apply_ridge_probe(torch.tensor(Z, dtype=torch.float32, device=model.device), W)
        .cpu()
        .numpy()
    )
    med_err = float(np.median(np.linalg.norm(pred - pos, axis=1)))
    return W, med_err


def run_eval(
    model: LeWMBackbone,
    W_probe: torch.Tensor,
    starts: np.ndarray,
    goals: np.ndarray,
    frame0: np.ndarray,
    goal_frames: np.ndarray,
    budget: int,
    cfg: PlannerConfig,
    cost_mode: str,
    hybrid_lam: float,
    clip_actions: bool,
    planner_seed: int,
    audit_first_decision: bool = False,
):
    """Run batched closed-loop iCEM planning (25-step commitment, standard layout)."""
    B = len(starts)
    zg_all = model.encode(goal_frames)
    sims = [TwoRoomEnv() for _ in range(B)]
    for i, sim in enumerate(sims):
        sim.reset_to(starts[i], goals[i])

    clip = None
    if clip_actions:
        lo = norm_action(-np.ones((25, 2))).reshape(5, 10)
        hi = norm_action(np.ones((25, 2))).reshape(5, 10)
        clip = (
            torch.as_tensor(np.minimum(lo, hi), dtype=torch.float32, device=model.device),
            torch.as_tensor(np.maximum(lo, hi), dtype=torch.float32, device=model.device),
        )

    def eval_cost(z_term: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        if cost_mode == "latent":
            return model.goal_cost(z_term, zg)
        p_hat = apply_ridge_probe(z_term, W_probe)
        p_goal = apply_ridge_probe(zg, W_probe)[:, None]
        probe_sq = (p_hat - p_goal).pow(2).sum(dim=-1)
        if cost_mode == "probe":
            return probe_sq
        return probe_sq + hybrid_lam * model.goal_cost(z_term, zg)

    gen = torch.Generator(device=model.device).manual_seed(planner_seed)
    success = np.zeros(B, dtype=bool)
    bufs = [[] for _ in range(B)]
    audit_info = {}

    for t in range(budget):
        if t % 25 == 0:
            active = [i for i in range(B) if not success[i]]
            if not active:
                break
            obs = np.stack([frame0[i] if t == 0 else sims[i].render() for i in active])
            z0 = model.encode(obs)
            zga = zg_all[active]

            def cost_fn(cand):
                z_term = model.rollout(z0, cand)[:, :, -1]
                return eval_cost(z_term, zga)

            acts_norm, _ = icem(
                cost_fn,
                len(active),
                cfg,
                gen,
                device=model.device,
                select="best",
                noise_beta=2.0,
                keep_frac=0.3,
                momentum=0.1,
                clip=clip,
            )

            # The simulator casts to float32 before clamping. Count only actions
            # that its clamp would actually change, keeping the roundoff audit separate.
            decoded = denorm_action(acts_norm.reshape(len(active), 25, 2).cpu().numpy())
            raw_plans = decoded.astype(np.float32)
            if not np.isfinite(raw_plans).all():
                raise ValueError("Non-finite action in selected plan")
            if clip_actions and np.any(np.abs(raw_plans) > 1):
                raise ValueError("Clipped plan exceeded the simulator bounds")
            if audit_first_decision and t == 0:
                with torch.no_grad():
                    z_pred = model.rollout(z0, acts_norm[:, None])[:, 0, -1]
                    pred_px = apply_ridge_probe(z_pred, W_probe)
                    goal_px = apply_ridge_probe(zga, W_probe)
                    audit_info["pred_probe_dist"] = (pred_px - goal_px).norm(dim=-1).cpu().numpy()
                    audit_info["pred_latent_l2"] = (z_pred - zga).pow(2).sum(dim=-1).cpu().numpy()
                    audit_info["mean_abs_action"] = float(np.abs(decoded).mean())
                    audit_info["frac_outside_float64"] = float((np.abs(decoded) > 1).mean())
                    audit_info["max_excess_float64"] = float(max(0, np.abs(decoded).max() - 1))
                    audit_info["frac_at_bound"] = float((np.abs(raw_plans) == 1).mean())
                    audit_info["frac_out_of_box"] = float((np.abs(raw_plans) > 1).mean())

            for j, i in enumerate(active):
                bufs[i] = list(raw_plans[j])

        for i in range(B):
            if success[i]:
                continue
            hit = sims[i].step(bufs[i].pop(0))
            if hit:
                success[i] = True

        if audit_first_decision and t == 24:
            true_pos = np.array([sims[i].pos for i in range(B)])
            audit_info["true_dist_t25"] = np.linalg.norm(true_pos - goals, axis=1)

    return success, audit_info


def main():
    p = argparse.ArgumentParser(
        description="Experiment 1: Goodhart readout exploitation & latent anchoring on TwoRoom."
    )
    p.add_argument(
        "--dataset", default="", help="Optional path to tworoom.h5 (empty = simulated episodes)"
    )
    p.add_argument("--n-eval", type=int, default=200, help="Episodes per goal family (far & near)")
    p.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Episode sampling seed (disjoint from dev seeds 42/43)",
    )
    p.add_argument("--planner-seeds", default="0,1", help="Comma-separated planner seeds")
    p.add_argument("--hybrid-lam", type=float, default=3.0, help="Latent L2 anchor weight lambda")
    p.add_argument("--out", default="runs/exp1_goodhart_test.json")
    args = p.parse_args()

    pseeds = [int(s) for s in args.planner_seeds.split(",")]
    model = LeWMBackbone()

    print("Loading episodes & fitting linear 2D position probe...")
    if args.dataset:
        far_data = load_episodes_from_h5(args.dataset, args.n_eval, offset=100, seed=args.seed)
        near_data = load_episodes_from_h5(args.dataset, args.n_eval, offset=25, seed=args.seed)
        exclude = set(far_data[4]) | set(near_data[4])
        W_probe, probe_med_err = fit_probe_from_h5(
            model, args.dataset, exclude, n_fit=400, seed=args.seed
        )
        fams = {"far": (far_data[:4], 150), "near": (near_data[:4], 50)}
    else:
        far_data = sample_synthetic_episodes(args.n_eval, offset=100, seed=args.seed)
        near_data = sample_synthetic_episodes(args.n_eval, offset=25, seed=args.seed)
        W_probe, probe_med_err = fit_probe_synthetic(model, n_fit=400, seed=args.seed)
        fams = {"far": (far_data, 150), "near": (near_data, 50)}
    held_frames = np.concatenate([far_data[3], near_data[3]])
    held_pos = np.concatenate([far_data[1], near_data[1]])
    decoded = apply_ridge_probe(model.encode(held_frames), W_probe).cpu().numpy()
    goal_error = float(np.median(np.linalg.norm(decoded - held_pos, axis=1)))
    print(f"Goal-frame median error = {goal_error:.2f} px")
    print(f"Probe fitted (in-sample median error = {probe_med_err:.2f} px).")

    budgets = {
        "weak": PlannerConfig(num_samples=64, n_iters=5, topk=8, horizon=5, action_dim=10),
        "strong": PlannerConfig(num_samples=300, n_iters=30, topk=30, horizon=5, action_dim=10),
    }

    # 1. Execution-contract ablation: unclipped vs clipped iCEM (64x5, probe cost)
    contract_res = {}
    outcomes = {}
    for clip_flag in (False, True):
        key = "clipped" if clip_flag else "unclipped"
        contract_res[key] = {}
        for fam, ((st, gl, f0, gf), bud) in fams.items():
            succs, stats = [], None
            for ps in pseeds:
                s, aud = run_eval(
                    model,
                    W_probe,
                    st,
                    gl,
                    f0,
                    gf,
                    bud,
                    budgets["weak"],
                    "probe",
                    args.hybrid_lam,
                    clip_flag,
                    ps,
                    audit_first_decision=(ps == pseeds[0]),
                )
                succs.append(s.astype(float))
                if ps == pseeds[0]:
                    stats = aud
            outcomes[key + "_" + fam] = np.stack(succs)
            mean_ep = np.mean(succs, axis=0)
            m, lo, hi = bootstrap_ci(mean_ep)
            contract_res[key][fam] = {
                "mean": m,
                "ci95": [lo, hi],
                "first_plan_seed": pseeds[0],
                "first_plan_components": int(len(st) * 25 * 2),
                "frac_outside_float64": stats["frac_outside_float64"],
                "max_excess_float64": stats["max_excess_float64"],
                "frac_at_bound": stats["frac_at_bound"],
                "mean_abs_action": stats["mean_abs_action"],
                "frac_out_of_box": stats["frac_out_of_box"],
            }
            print(
                f"[Contract {key:9s} | {fam:4s}] {fmt_pct(m, lo, hi)}  (out-of-box: {100 * stats['frac_out_of_box']:.1f}%)"
            )

    # A source episode may supply both offsets. Resample its outcomes together.
    if args.dataset:
        episode_ids = np.concatenate([far_data[4], near_data[4]])
    else:
        episode_ids = np.arange(2 * args.n_eval)

    def mixture_ci(far, near):
        _, index = np.unique(episode_ids, return_inverse=True)
        counts = np.bincount(index)
        totals = np.bincount(index, weights=np.concatenate([far, near]))
        draws = np.random.default_rng(0).integers(len(counts), size=(4000, len(counts)))
        estimates = totals[draws].sum(1) / counts[draws].sum(1)
        low, high = np.percentile(estimates, [2.5, 97.5])
        return float(totals.sum() / counts.sum()), float(low), float(high)

    # 2. Main 2x3 matrix: Weak vs Strong clipped iCEM x {latent, probe, anchored}
    raw_ep = {}
    summary = {}
    goodhart_diag = {}
    for bname, cfg in budgets.items():
        summary[bname] = {}
        for cost_mode in ("latent", "probe", "anchored"):
            summary[bname][cost_mode] = {}
            for fam, ((st, gl, f0, gf), bud) in fams.items():
                succs = []
                aud0 = None
                for ps in pseeds:
                    do_audit = bname == "strong" and fam == "near" and ps == pseeds[0]
                    s, aud = run_eval(
                        model,
                        W_probe,
                        st,
                        gl,
                        f0,
                        gf,
                        bud,
                        cfg,
                        cost_mode,
                        args.hybrid_lam,
                        True,
                        ps,
                        audit_first_decision=do_audit,
                    )
                    succs.append(s.astype(float))
                    if do_audit:
                        aud0 = (s, aud)
                outcomes[f"{bname}_{cost_mode}_{fam}"] = np.stack(succs)
                if bname == "weak" and cost_mode == "probe":
                    if not np.array_equal(succs, outcomes["clipped_" + fam]):
                        raise RuntimeError(f"Repeated clipped probe outcomes differ for {fam}")
                ep_avg = np.mean(succs, axis=0)
                raw_ep[(bname, cost_mode, fam)] = ep_avg
                m, lo, hi = bootstrap_ci(ep_avg)
                summary[bname][cost_mode][fam] = {"mean": m, "ci95": [lo, hi]}
                print(f"[{bname:6s} | {cost_mode:8s} | {fam:4s}] {fmt_pct(m, lo, hi)}")

                if aud0 is not None:
                    s0, aud = aud0
                    fail = ~s0
                    goodhart_diag[cost_mode] = {
                        "n_fail_seed0": int(fail.sum()),
                        "all_pred_probe_dist_px": float(aud["pred_probe_dist"].mean()),
                        "all_true_dist_t25_px": float(aud["true_dist_t25"].mean()),
                        "all_pred_latent_l2": float(aud["pred_latent_l2"].mean()),
                        "fail_pred_probe_dist_px": float(aud["pred_probe_dist"][fail].mean())
                        if fail.any()
                        else None,
                        "fail_true_dist_t25_px": float(aud["true_dist_t25"][fail].mean())
                        if fail.any()
                        else None,
                        "fail_pred_latent_l2": float(aud["pred_latent_l2"][fail].mean())
                        if fail.any()
                        else None,
                    }

            m, lo, hi = mixture_ci(
                raw_ep[bname, cost_mode, "far"], raw_ep[bname, cost_mode, "near"]
            )
            summary[bname][cost_mode]["mixture"] = {"mean": m, "ci95": [lo, hi]}

    # Key paired contrasts (including Goodhart budget x objective interaction)
    def contrast(a, b, fam=None):
        if fam is None:
            m, lo, hi = mixture_ci(
                raw_ep[(*a, "far")] - raw_ep[(*b, "far")],
                raw_ep[(*a, "near")] - raw_ep[(*b, "near")],
            )
        else:
            m, lo, hi = bootstrap_ci(raw_ep[(*a, fam)] - raw_ep[(*b, fam)])
        return {"diff": m, "ci95": [lo, hi]}

    inter_near = (raw_ep[("strong", "probe", "near")] - raw_ep[("strong", "latent", "near")]) - (
        raw_ep[("weak", "probe", "near")] - raw_ep[("weak", "latent", "near")]
    )
    im, ilo, ihi = bootstrap_ci(inter_near)

    contrasts = {
        "anchored_vs_probe_weak_mix": contrast(("weak", "anchored"), ("weak", "probe")),
        "anchored_vs_probe_strong_mix": contrast(("strong", "anchored"), ("strong", "probe")),
        "anchored_vs_latent_weak_mix": contrast(("weak", "anchored"), ("weak", "latent")),
        "anchored_vs_latent_strong_mix": contrast(("strong", "anchored"), ("strong", "latent")),
        "anchored_vs_probe_strong_near": contrast(
            ("strong", "anchored"), ("strong", "probe"), "near"
        ),
        "goodhart_interaction_near": {"diff": im, "ci95": [ilo, ihi]},
    }
    print("\n--- Key Paired Contrasts ---")
    for k, v in contrasts.items():
        print(f"  {k:34s}: {fmt_pct(v['diff'], v['ci95'][0], v['ci95'][1], signed=True)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path.with_suffix(".npz"), episode_ids=episode_ids, planner_seeds=pseeds, **outcomes
    )
    payload = {
        "config": vars(args),
        "probe_fit_median_err_px": probe_med_err,
        "probe_goal_median_err_px": goal_error,
        "contract": contract_res,
        "matrix": summary,
        "contrasts": contrasts,
        "goodhart_audit_strong_near": goodhart_diag,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
