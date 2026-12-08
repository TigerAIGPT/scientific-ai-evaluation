"""
run_phase2.py -- Phase 2 experiment: adaptive policies vs baselines.

Design
------
* Scenarios come from the held-out TEST family (depth band [55, 90] m and
  resistivity band [7, 20] ohm-m, both disjoint from the train family;
  see em_adaptive.FAMILIES). Policies were designed without reference to
  test-family outcomes.
* Each episode runs once to the maximum budget (25) and is scored at the
  checkpoints {10, 15, 25}; because every policy is a function of the
  observations only, checkpoint scores equal what a run stopped at that
  budget would give. This yields the error-vs-budget curve from one
  trajectory per (scenario, policy).
* Noise and policy RNG streams are seeded per scenario (1000+i / 5000+i),
  matched across policies, following the Phase 1 smoke-run convention.
* Estimates and 90% credible intervals come from the grid posterior
  (em_adaptive.GridPosterior); the MAP estimate coincides with the
  Phase 1 grid-search estimator.

Outputs: results_phase2.json and results_phase2.md in this directory.
Use --quick for a small validation run (writes *_quick outputs).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from em_env import FixedGridPolicy, Observation, RandomPolicy, observe
from em_adaptive import (GreedyInfoGainPolicy, GridPosterior,
                         UncertaintySamplingPolicy,
                         generate_scenario_family)

HERE = Path(__file__).resolve().parent
BUDGETS = [10, 15, 25]
NOISE_REL = 0.03
SEED = 20261207
POLICY_NAMES = ["random", "fixed-grid", "uncertainty", "info-gain"]


def make_policy(name: str, rng_policy: np.random.Generator):
    if name == "random":
        return RandomPolicy(rng_policy)
    if name == "fixed-grid":
        return FixedGridPolicy()
    if name == "uncertainty":
        return UncertaintySamplingPolicy(noise_rel=NOISE_REL)
    if name == "info-gain":
        return GreedyInfoGainPolicy(rng_policy, noise_rel=NOISE_REL)
    raise ValueError(name)


def run_episode_checkpoints(scenario, policy, rng_noise):
    """Run to max(BUDGETS), scoring the grid posterior at each checkpoint."""
    observations: list[Observation] = []
    posterior = GridPosterior(noise_rel=NOISE_REL)
    out = {}
    t0 = time.time()
    for step in range(1, max(BUDGETS) + 1):
        action = policy.select(observations)
        value = observe(scenario, action, rng_noise, noise_rel=NOISE_REL)
        obs = Observation(action=action, value=value)
        observations.append(obs)
        posterior.update_observation(obs)
        if step in BUDGETS:
            est_d, est_r = posterior.map_estimate()
            d_lo, d_hi = posterior.depth_interval(0.90)
            r_lo, r_hi = posterior.res_interval(0.90)
            out[step] = {
                "depth_error": abs(est_d - scenario.target_top),
                "postmean_depth_error": abs(posterior.mean_depth()
                                            - scenario.target_top),
                "res_factor_error": float(np.exp(abs(
                    np.log(est_r / scenario.target_res)))),
                "depth_covered": bool(d_lo <= scenario.target_top <= d_hi),
                "res_covered": bool(r_lo <= scenario.target_res <= r_hi),
                "depth_interval_width": d_hi - d_lo,
                "n_measurements": step,
            }
    wall = time.time() - t0
    for step in BUDGETS:
        out[step]["episode_wall_s"] = wall
    return out


def aggregate(records: list[dict]) -> dict:
    def stats(key):
        v = np.array([r[key] for r in records], dtype=float)
        return {"mean": float(v.mean()), "median": float(np.median(v)),
                "std": float(v.std())}

    return {
        "n_scenarios": len(records),
        "depth_error": stats("depth_error"),
        "postmean_depth_error": stats("postmean_depth_error"),
        "res_factor_error": stats("res_factor_error"),
        "depth_coverage90": float(np.mean([r["depth_covered"]
                                           for r in records])),
        "res_coverage90": float(np.mean([r["res_covered"]
                                         for r in records])),
        "depth_interval_width": stats("depth_interval_width"),
        "measurements_used": float(np.mean([r["n_measurements"]
                                            for r in records])),
        "mean_episode_wall_s": float(np.mean([r["episode_wall_s"]
                                              for r in records])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small validation run (8 scenarios)")
    ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    n_scen = 8 if args.quick else args.n
    suffix = "_quick" if args.quick else ""

    rng_scen = np.random.default_rng(SEED)
    scenarios = [generate_scenario_family(rng_scen, "test")
                 for _ in range(n_scen)]

    print(f"Phase 2: {n_scen} TEST-family scenarios, budgets {BUDGETS}, "
          f"noise {NOISE_REL:.0%}, seed {SEED}")
    results = {"meta": {
        "family": "test (depth [55,90] m, res [7,20] ohm-m; both bands "
                  "held out vs train)",
        "n_scenarios": n_scen, "budgets": BUDGETS, "noise_rel": NOISE_REL,
        "seed": SEED, "policies": POLICY_NAMES,
        "note": "checkpoint scoring along a single budget-25 trajectory "
                "per (scenario, policy); noise/policy seeds matched "
                "across policies (1000+i / 5000+i)",
    }, "policies": {}}

    t_all = time.time()
    for name in POLICY_NAMES:
        per_budget = {b: [] for b in BUDGETS}
        for i, scen in enumerate(scenarios):
            rng_noise = np.random.default_rng(1000 + i)
            rng_policy = np.random.default_rng(5000 + i)
            policy = make_policy(name, rng_policy)
            ep = run_episode_checkpoints(scen, policy, rng_noise)
            for b in BUDGETS:
                per_budget[b].append(ep[b])
        results["policies"][name] = {str(b): aggregate(per_budget[b])
                                     for b in BUDGETS}
        r25 = results["policies"][name]["25"]
        print(f"[{name}] budget 25: depth err mean {r25['depth_error']['mean']:.2f} m "
              f"median {r25['depth_error']['median']:.2f} m, "
              f"res x{r25['res_factor_error']['mean']:.2f}, "
              f"depth coverage90 {r25['depth_coverage90']:.2f}")
    results["meta"]["total_wall_s"] = time.time() - t_all

    (HERE / f"results_phase2{suffix}.json").write_text(
        json.dumps(results, indent=2))

    # Markdown table: one block per budget.
    lines = ["# Phase 2 results — adaptive policies vs baselines",
             "",
             f"Test family (held out): depth 55–90 m, resistivity 7–20 Ω·m. "
             f"{n_scen} scenarios, 3% relative noise, seed {SEED}. "
             "MAP estimates and 90% credible intervals from the grid posterior.",
             ""]
    for b in BUDGETS:
        lines += [f"## Budget = {b} measurements", "",
                  "| Policy | Depth err mean (m) | Depth err median (m) | "
                  "Post-mean depth err (m) | Res factor err (×) | "
                  "Depth coverage@90% | Res coverage@90% | "
                  "Mean 90% depth-interval width (m) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in POLICY_NAMES:
            r = results["policies"][name][str(b)]
            lines.append(
                f"| {name} | {r['depth_error']['mean']:.2f} | "
                f"{r['depth_error']['median']:.2f} | "
                f"{r['postmean_depth_error']['mean']:.2f} | "
                f"{r['res_factor_error']['mean']:.2f} | "
                f"{r['depth_coverage90']:.2f} | "
                f"{r['res_coverage90']:.2f} | "
                f"{r['depth_interval_width']['mean']:.1f} |")
        lines.append("")
    lines.append(f"Total wall time: {results['meta']['total_wall_s']:.1f} s. "
                 "Full per-policy/per-budget aggregates (incl. std and "
                 "episode wall times) in results_phase2.json.")
    (HERE / f"results_phase2{suffix}.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote results_phase2{suffix}.json / .md "
          f"({results['meta']['total_wall_s']:.1f} s total)")


if __name__ == "__main__":
    main()
