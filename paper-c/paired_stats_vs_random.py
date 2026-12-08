import json, sys
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/goals/eb-2-niw/hidden_files/paper-a")
import run_phase2 as rp
from em_adaptive import generate_scenario_family

# Reproduce Paper A Phase 2 random policy per-scenario, identical seeding
rng_scen = np.random.default_rng(rp.SEED)
scenarios = [generate_scenario_family(rng_scen, "test") for _ in range(120)]
rand_err = {b: [] for b in rp.BUDGETS}
for i, scen in enumerate(scenarios):
    rng_noise = np.random.default_rng(1000 + i)
    rng_policy = np.random.default_rng(5000 + i)
    pol = rp.make_policy("random", rng_policy)
    ep = rp.run_episode_checkpoints(scen, pol, rng_noise)
    for b in rp.BUDGETS:
        rand_err[b].append(ep[b]["depth_error"])

# Verify against published aggregates
pub = json.load(open("/home/hatch/workspace/goals/eb-2-niw/hidden_files/paper-a/results_phase2.json"))
for b in rp.BUDGETS:
    m = float(np.mean(rand_err[b]))
    pm = pub["policies"]["random"][str(b)]["depth_error"]["mean"]
    print(f"budget {b}: reproduced random mean {m:.4f} vs published {pm:.4f}  diff {abs(m-pm):.2e}")
    assert abs(m - pm) < 1e-9

# Paper C per-scenario from checkpoint
ck = json.load(open("/home/hatch/workspace/goals/eb-2-niw/hidden_files/paper-c/results_run2_checkpoint.json"))
assert len(ck) == 120
from scipy import stats
rng = np.random.default_rng(20261208)
out = {}
for b in (10, 15, 25):
    llm = np.array([ck[str(i)][str(b)]["depth_error"] for i in range(120)])
    rnd = np.array(rand_err[b])
    d = llm - rnd
    # paired bootstrap 95% CI for mean difference
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w = stats.wilcoxon(llm, rnd)
    out[b] = dict(llm_mean=float(llm.mean()), rand_mean=float(rnd.mean()),
                  mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi),
                  wilcoxon_stat=float(w.statistic), wilcoxon_p=float(w.pvalue),
                  llm_better=int((d < 0).sum()), rand_better=int((d > 0).sum()), ties=int((d == 0).sum()))
    print(f"B={b}: LLM {llm.mean():.2f} vs random {rnd.mean():.2f}; mean diff {d.mean():+.2f} m, "
          f"bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]; Wilcoxon W={w.statistic:.0f}, p={w.pvalue:.3g}; "
          f"LLM better in {int((d<0).sum())}/120, random better in {int((d>0).sum())}/120")
json.dump(out, open("/tmp/paired_stats.json", "w"), indent=2)
