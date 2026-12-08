"""
run_phase2_seeds.py -- Across-seed replication of the Phase 2 protocol.

Runs the exact Phase 2 protocol (TEST family, 120 scenarios, budgets
{10, 15, 25}, 3% noise, matched per-scenario noise/policy streams
1000+i / 5000+i, checkpoint scoring) under three additional master
seeds: 20261208, 20261209, 20261210. The master seed drives only the
scenario draws; everything else follows run_phase2.py unchanged.

Outputs: results_phase2_seeds.json / .md, including an across-seed
summary over all four seeds (the original 20261207 aggregates are read
from results_phase2.json): per policy and budget, the mean and sample
standard deviation (ddof=1) of the per-seed mean depth error.
"""

import json
import time
from pathlib import Path

import numpy as np

from run_phase2 import (BUDGETS, POLICY_NAMES, aggregate, make_policy,
                        run_episode_checkpoints)
from em_adaptive import generate_scenario_family

HERE = Path(__file__).resolve().parent
NEW_SEEDS = [20261208, 20261209, 20261210]
ORIGINAL_SEED = 20261207
N_SCEN = 120


def run_seed(seed: int) -> dict:
    rng_scen = np.random.default_rng(seed)
    scenarios = [generate_scenario_family(rng_scen, "test")
                 for _ in range(N_SCEN)]
    policies = {}
    for name in POLICY_NAMES:
        per_budget = {b: [] for b in BUDGETS}
        for i, scen in enumerate(scenarios):
            rng_noise = np.random.default_rng(1000 + i)
            rng_policy = np.random.default_rng(5000 + i)
            policy = make_policy(name, rng_policy)
            ep = run_episode_checkpoints(scen, policy, rng_noise)
            for b in BUDGETS:
                per_budget[b].append(ep[b])
        policies[name] = {str(b): aggregate(per_budget[b]) for b in BUDGETS}
        r25 = policies[name]["25"]
        print(f"  seed {seed} [{name}] B=25 depth err mean "
              f"{r25['depth_error']['mean']:.2f} m, median "
              f"{r25['depth_error']['median']:.2f} m, res "
              f"x{r25['res_factor_error']['mean']:.2f}, depth cov90 "
              f"{r25['depth_coverage90']:.2f}")
    return policies


def main():
    t_all = time.time()
    seeds_out = {}
    for seed in NEW_SEEDS:
        print(f"Phase 2 replication: seed {seed}")
        seeds_out[str(seed)] = run_seed(seed)

    # Across-seed summary over all four seeds (original + replications).
    orig = json.loads((HERE / "results_phase2.json").read_text())
    all_seed_policies = {str(ORIGINAL_SEED): orig["policies"], **seeds_out}
    seed_order = [str(ORIGINAL_SEED)] + [str(s) for s in NEW_SEEDS]
    across = {}
    for name in POLICY_NAMES:
        across[name] = {}
        for b in BUDGETS:
            vals = [all_seed_policies[s][name][str(b)]["depth_error"]["mean"]
                    for s in seed_order]
            across[name][str(b)] = {
                "per_seed_mean_depth_error": vals,
                "mean_across_seeds": float(np.mean(vals)),
                "sd_across_seeds": float(np.std(vals, ddof=1)),
            }

    results = {
        "meta": {
            "experiment": "Phase 2 across-seed replication (TEST family)",
            "family": "test (depth [55,90] m, res [7,20] ohm-m; both bands "
                      "held out vs train)",
            "n_scenarios_per_seed": N_SCEN,
            "budgets": BUDGETS,
            "noise_rel": 0.03,
            "new_seeds": NEW_SEEDS,
            "original_seed": ORIGINAL_SEED,
            "policies": POLICY_NAMES,
            "note": "Identical protocol to run_phase2.py; the master seed "
                    "drives scenario draws only. Per-scenario noise/policy "
                    "streams (1000+i / 5000+i) matched across policies as "
                    "in Phase 2. Across-seed sd is the sample standard "
                    "deviation (ddof=1) of the per-seed mean depth errors "
                    "over the four seeds.",
            "total_wall_s": time.time() - t_all,
        },
        "seeds": seeds_out,
        "across_seeds": across,
    }
    (HERE / "results_phase2_seeds.json").write_text(
        json.dumps(results, indent=2))

    lines = [
        "# Phase 2 across-seed replication — TEST family",
        "",
        f"Identical protocol to Phase 2 (120 scenarios per seed, budgets "
        f"{{10, 15, 25}}, 3% relative noise, matched noise/policy streams), "
        f"run under three additional master seeds "
        f"({', '.join(str(s) for s in NEW_SEEDS)}). The original seed "
        f"{ORIGINAL_SEED} aggregates are taken from results_phase2.json.",
        "",
        "## Mean depth error (m) at budget 25, by seed",
        "",
        "| Policy | 20261207 | 20261208 | 20261209 | 20261210 | "
        "Mean ± sd (4 seeds) |",
        "|---|---|---|---|---|---|",
    ]
    for name in POLICY_NAMES:
        a = across[name]["25"]
        vals = a["per_seed_mean_depth_error"]
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) +
            f" | {a['mean_across_seeds']:.2f} ± {a['sd_across_seeds']:.2f} |")
    lines += [
        "",
        "## Mean depth error (m) across seeds, all budgets (mean ± sd)",
        "",
        "| Policy | B = 10 | B = 15 | B = 25 |",
        "|---|---|---|---|",
    ]
    for name in POLICY_NAMES:
        cells = []
        for b in BUDGETS:
            a = across[name][str(b)]
            cells.append(f"{a['mean_across_seeds']:.2f} ± "
                         f"{a['sd_across_seeds']:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Across-seed sd is the sample standard deviation (ddof=1) of the "
        f"per-seed means over the four seeds. Full per-seed, per-budget "
        f"aggregates in results_phase2_seeds.json. Total wall time: "
        f"{results['meta']['total_wall_s']:.1f} s.",
    ]
    (HERE / "results_phase2_seeds.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote results_phase2_seeds.json / .md "
          f"({results['meta']['total_wall_s']:.1f} s total)")
    for name in POLICY_NAMES:
        a = across[name]["25"]
        print(f"[{name}] B=25 across seeds: "
              f"{a['mean_across_seeds']:.2f} ± {a['sd_across_seeds']:.2f} m")


if __name__ == "__main__":
    main()
