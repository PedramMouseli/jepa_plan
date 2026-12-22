"""Record two matched examples of the effect of temporal cost aggregation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp2_adapt_and_sumcost import evaluate_model, load_predictor
from jepa_plan.env import WALL_X, VariableTwoRoom, canonical_layout, evaluation_set
from jepa_plan.models import LeWMBackbone


def replay(ep, layout, trace):
    sim = VariableTwoRoom()
    sim.reset(layout, ep["bg"], ep["start"], ep["target"])
    actions, path = trace["actions"], trace["path"]
    if not 1 <= len(actions) <= 80 or (not trace["hit"] and len(actions) != 80):
        raise ValueError("Invalid episode length")
    np.testing.assert_array_equal(sim.pos, path[0])
    for step, (action, pos) in enumerate(zip(actions, path[1:], strict=True), 1):
        hit = sim.step(action)
        np.testing.assert_array_equal(sim.pos, pos)
        if hit != (trace["hit"] and step == len(actions)):
            raise ValueError(f"Termination mismatch at step {step}")


def select(contexts, episodes, terminal, summed):
    pairs = list(zip(episodes, terminal, summed, strict=True))
    examples = []
    used = set()
    for winner in ("sum", "terminal"):
        for i, (ep, left, right) in enumerate(pairs):
            layout = contexts[ep["ctx"]]
            key = canonical_layout(layout)
            if key in used or left["hit"] == right["hit"] or right["hit"] != (winner == "sum"):
                continue
            miss = left if winner == "sum" else right
            end = miss["path"][-1][0] - WALL_X
            goal = ep["target"][0] - WALL_X
            if (winner == "sum" and end * goal <= 0) or (winner == "terminal" and end * goal >= 0):
                continue
            example = dict(index=i, layout=layout, start=ep["start"], goal=ep["target"], bg=ep["bg"])
            for name, trace in [("terminal", left), ("sum", right)]:
                example[name] = trace["path"]
                example[name + "_hit"] = trace["hit"]
                if "actions" in trace:
                    example[name + "_actions"] = trace["actions"]
            examples.append(example)
            used.add(key)
            break
        else:
            raise ValueError(f"No qualifying {winner} win on a distinct layout. Increase --n-limit.")
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--n-limit", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = evaluation_set(args.manifest)
    contexts = data["contexts"]
    episodes = data["episodes"][:args.n_limit]
    if args.n_limit < 1 or not episodes:
        parser.error("A positive episode count is required")
    backbone = LeWMBackbone(args.encoder)
    predictor = load_predictor("B3", 128, str(args.predictor))
    runs = {}
    for cost in ("terminal", "sum"):
        traces = []
        result = evaluate_model(backbone, predictor, contexts, episodes, cost, 0, traces=traces)
        for ep, trace, success in zip(episodes, traces, result["success"], strict=True):
            replay(ep, contexts[ep["ctx"]], trace)
            if trace["hit"] != bool(success):
                raise ValueError("Evaluator and trace disagree")
        print(cost, len(traces), "verified episodes,", int(result["success"].sum()), "hits")
        runs[cost] = traces
    if args.check_only:
        return
    examples = select(contexts, episodes, runs["terminal"], runs["sum"])
    record = {
        "episodes_checked": len(episodes),
        "planner_seed": 0,
        "encoder_sha256": hashlib.sha256(args.encoder.read_bytes()).hexdigest(),
        "predictor_sha256": hashlib.sha256(args.predictor.read_bytes()).hexdigest(),
        "split": args.manifest.name if args.manifest else "evaluation_set()",
        "examples": examples,
    }
    out = Path(__file__).resolve().parents[1] / "assets" / "cost_trajectories.json"
    out.write_text(json.dumps(record) + "\n")
    print(out, [ep["index"] for ep in examples])


if __name__ == "__main__":
    main()
