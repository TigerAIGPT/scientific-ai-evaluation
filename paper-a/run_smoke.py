"""
run_smoke.py -- Tiny smoke experiment for the Paper A environment prototype.

Runs N random scenarios under both baseline policies (random, fixed-grid)
with the same scenario set and matched noise seeds, and reports mean/median
target-depth error and mean multiplicative resistivity error per policy.
"""

import time

import numpy as np

from em_env import (FixedGridPolicy, RandomPolicy, generate_scenario,
                    run_episode)

N_SCENARIOS = 10
BUDGET = 15
NOISE_REL = 0.03
SEED = 20261206


def main():
    rng_scen = np.random.default_rng(SEED)
    scenarios = [generate_scenario(rng_scen) for _ in range(N_SCENARIOS)]

    print(f"Smoke run: {N_SCENARIOS} scenarios, budget={BUDGET} measurements, "
          f"noise={NOISE_REL:.0%} relative, seed={SEED}")
    t0 = time.time()
    for policy_name in ["random", "fixed-grid"]:
        results = []
        for i, scen in enumerate(scenarios):
            # Matched per-scenario seeds across policies for a fair comparison.
            rng_noise = np.random.default_rng(1000 + i)
            rng_policy = np.random.default_rng(5000 + i)
            policy = (RandomPolicy(rng_policy) if policy_name == "random"
                      else FixedGridPolicy())
            results.append(run_episode(scen, policy, BUDGET, rng_noise,
                                       noise_rel=NOISE_REL))
        d_err = np.array([r.depth_error for r in results])
        r_err = np.array([r.res_factor_error for r in results])
        print(f"\n[{policy_name}]")
        print(f"  depth error  mean {d_err.mean():6.2f} m   median {np.median(d_err):6.2f} m")
        print(f"  res factor error (x)  mean {r_err.mean():5.2f}")
        for r in results:
            print(f"    true top {r.scenario.target_top:5.1f} m / {r.scenario.target_res:5.2f} ohm-m"
                  f"  ->  est {r.est_depth:5.1f} m / {r.est_res:5.2f} ohm-m"
                  f"  (depth err {r.depth_error:5.1f} m)")
    print(f"\nTotal wall time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
