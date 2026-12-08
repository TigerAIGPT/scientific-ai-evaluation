"""
run_paper_c.py -- Paper C experiment: LLM agent as acquisition policy.

Protocol: IDENTICAL to Paper A Phase 2 (run_phase2.py), so numbers are
directly comparable with results_phase2.json:

* Scenarios from the held-out TEST family (depth [55, 90] m, resistivity
  [7, 20] ohm-m), generated with rng = default_rng(SEED), SEED = 20261207.
* Each episode runs once to the max budget (25) and is scored at the
  checkpoints {10, 15, 25} from the grid posterior (MAP + 90% credible
  intervals), exactly as in Phase 2.
* Observation-noise stream seeded per scenario (1000 + i), matched across
  policies. (The LLM policy has no RNG stream of its own; real backends
  are called at temperature 0.)
* Noise 3% relative, as in Phase 2.

Cost accounting (new in Paper C): per episode we record LLM calls,
prompt/completion tokens, parse failures, fallbacks, and USD cost, and
report means per budget checkpoint (calls/tokens accumulate along the
trajectory, so checkpoint rows show the spend up to that budget).

Usage:
  python run_paper_c.py --backend mock --n 8          # pipeline dry-run
  python run_paper_c.py --backend openai --model gpt-5-mini --n 30   # pilot
  python run_paper_c.py --backend anthropic --model claude-sonnet-4-5 --full

Outputs: results.json / results.md in this directory (meta records the
backend and model; mock runs are flagged as pipeline validation only).
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_A = HERE.parent / "paper-a"
sys.path.insert(0, str(PAPER_A))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402  (after the path setup above)
from em_env import Observation, observe                       # noqa: E402
from em_adaptive import GridPosterior, generate_scenario_family  # noqa: E402
from llm_policy import LLMAgentPolicy, make_backend, prompt_hash  # noqa: E402

BUDGETS = [10, 15, 25]
NOISE_REL = 0.03
SEED = 20261207
BASELINE_NAMES = ["random", "fixed-grid", "uncertainty", "info-gain"]


def run_episode_checkpoints(scenario, policy, rng_noise):
    """Same checkpoint scoring as run_phase2.py, plus usage snapshots."""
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
                "usage": policy.usage_summary(),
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

    def usage_mean(key):
        vals = [r["usage"][key] for r in records
                if r["usage"][key] is not None]
        return float(np.mean(vals)) if vals else None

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
        "llm_calls_per_episode": usage_mean("llm_calls"),
        "prompt_tokens_per_episode": usage_mean("prompt_tokens"),
        "completion_tokens_per_episode": usage_mean("completion_tokens"),
        "cost_usd_per_episode": usage_mean("cost_usd"),
        "parse_failures_total": int(sum(r["usage"]["parse_failures"]
                                        for r in records)),
        "fallbacks_total": int(sum(r["usage"]["fallbacks"]
                                   for r in records)),
        "tokens_estimated": bool(records[0]["usage"]["tokens_estimated"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mock", "openai", "anthropic"],
                    default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=30,
                    help="number of test scenarios (pilot default 30)")
    ap.add_argument("--full", action="store_true",
                    help="full Phase 2 scale: 120 scenarios")
    ap.add_argument("--start", type=int, default=0,
                    help="index of the first scenario to run (resume "
                         "support: scenarios are always generated from "
                         "index 0, so --start k --n m runs scenarios "
                         "k..k+m-1 of the same sequence)")
    ap.add_argument("--out-prefix", default="results",
                    help="output file prefix (results.json/.md by "
                         "default; use e.g. results_run2 for a resumed "
                         "chunk so earlier outputs are not overwritten)")
    args = ap.parse_args()
    n_scen = 120 if args.full else args.n
    ckpt_path = HERE / f"{args.out_prefix}_checkpoint.json"

    backend = make_backend(args.backend, args.model)
    model_name = getattr(backend, "model", args.model)

    rng_scen = np.random.default_rng(SEED)
    scenarios = [generate_scenario_family(rng_scen, "test")
                 for _ in range(args.start + n_scen)]

    print(f"Paper C: scenarios {args.start}..{args.start + n_scen - 1} "
          f"of the TEST-family sequence, budgets {BUDGETS}, "
          f"noise {NOISE_REL:.0%}, seed {SEED}, backend={args.backend} "
          f"model={model_name}")
    results = {"meta": {
        "paper": "C (LLM agent as acquisition policy)",
        "family": "test (depth [55,90] m, res [7,20] ohm-m; both bands "
                  "held out vs train)",
        "n_scenarios": n_scen, "budgets": BUDGETS, "noise_rel": NOISE_REL,
        "seed": SEED,
        "protocol": "identical to Paper A Phase 2 (run_phase2.py); "
                    "checkpoint scoring along a single budget-25 "
                    "trajectory per scenario; noise seeds 1000+i matched "
                    "across policies",
        "backend": args.backend, "model": model_name,
        "prompt_template": "prompt_template.txt",
        "prompt_sha256": prompt_hash(),
        "temperature": getattr(backend, "temperature", 0),
        "max_tokens": getattr(backend, "max_tokens", None),
        "baselines_source": "Paper A results_phase2.json (same seed, "
                            "same scenarios, same noise streams)",
    }}
    if args.backend == "mock":
        results["meta"]["warning"] = (
            "PIPELINE VALIDATION ONLY: the mock backend is a scripted "
            "responder, not a language model. These numbers validate the "
            "harness (rendering, parsing, fallback, accounting) and must "
            "NOT be reported as LLM agent results.")

    # Checkpointing: per-scenario records are saved after every episode
    # so an interrupted run (e.g., the sandbox reaping a long background
    # process) can be resumed without losing completed scenarios. The
    # checkpoint is keyed by global scenario index; JSON turns the
    # per-episode budget keys into strings, converted back on load.
    done: dict[int, dict] = {}
    if ckpt_path.exists():
        raw = json.loads(ckpt_path.read_text())
        done = {int(i): {int(b): rec for b, rec in eps.items()}
                for i, eps in raw.items()}
        print(f"  checkpoint: {len(done)} scenario(s) already complete "
              f"in {ckpt_path.name}")
    per_budget = {b: [] for b in BUDGETS}
    t_all = time.time()
    for j in range(n_scen):
        i = args.start + j
        if i in done:
            ep = done[i]
        else:
            rng_noise = np.random.default_rng(1000 + i)
            policy = LLMAgentPolicy(backend, budget_total=max(BUDGETS),
                                    noise_rel=NOISE_REL)
            ep = run_episode_checkpoints(scenarios[i], policy, rng_noise)
            done[i] = ep
            ckpt_path.write_text(json.dumps(
                {str(k): {str(b): r for b, r in v.items()}
                 for k, v in done.items()}))
            u = ep[max(BUDGETS)]["usage"]
            print(f"  scenario {i + 1}/{args.start + n_scen}: depth err "
                  f"@25 {ep[25]['depth_error']:.1f} m, "
                  f"calls {u['llm_calls']}, tokens {u['prompt_tokens']}"
                  f"+{u['completion_tokens']}, "
                  f"fallbacks {u['fallbacks']}")
        for b in BUDGETS:
            per_budget[b].append(ep[b])
    results["policies"] = {"llm-agent": {str(b): aggregate(per_budget[b])
                                         for b in BUDGETS}}
    results["meta"]["total_wall_s"] = time.time() - t_all
    results["meta"]["scenario_indices"] = [args.start,
                                           args.start + n_scen]

    (HERE / f"{args.out_prefix}.json").write_text(json.dumps(results,
                                                             indent=2))

    # ---- Markdown: agent row alongside Paper A baselines -----------------
    base = json.loads((PAPER_A / "results_phase2.json").read_text())
    base_pol = base["policies"]
    hdr = ("| Policy | Depth err mean (m) | Depth err median (m) | "
           "Post-mean depth err (m) | Res factor err (×) | "
           "Depth coverage@90% | Res coverage@90% | "
           "Mean 90% depth-interval width (m) |")
    sep = "|---|---|---|---|---|---|---|---|"

    def row(name, r):
        return (f"| {name} | {r['depth_error']['mean']:.2f} | "
                f"{r['depth_error']['median']:.2f} | "
                f"{r['postmean_depth_error']['mean']:.2f} | "
                f"{r['res_factor_error']['mean']:.2f} | "
                f"{r['depth_coverage90']:.2f} | "
                f"{r['res_coverage90']:.2f} | "
                f"{r['depth_interval_width']['mean']:.1f} |")

    lines = ["# Paper C results — LLM agent as acquisition policy", ""]
    if args.backend == "mock":
        lines += ["> **PIPELINE VALIDATION ONLY.** The backend for this run "
                  "is the scripted mock responder, not a language model. "
                  "These numbers validate the harness end to end and must "
                  "not be reported as LLM agent results.", ""]
    lines += [
        f"Test family (held out): depth 55–90 m, resistivity 7–20 Ω·m. "
        f"{n_scen} scenarios, 3% relative noise, seed {SEED}. Protocol "
        "identical to Paper A Phase 2; baseline rows are Paper A's "
        "Phase 2 numbers on the same scenarios (120-scenario run).",
        "",
        f"Backend: `{args.backend}`, model: `{model_name}`, "
        f"temperature {results['meta']['temperature']}. Prompt: "
        f"`prompt_template.txt` (sha256 {prompt_hash()[:16]}…).",
        ""]
    for b in BUDGETS:
        lines += [f"## Budget = {b} measurements", "", hdr, sep]
        for name in BASELINE_NAMES:
            lines.append(row(name, base_pol[name][str(b)]))
        lines.append(row("llm-agent", results["policies"]["llm-agent"][str(b)]))
        lines.append("")
    agg25 = results["policies"]["llm-agent"]["25"]
    cost = agg25["cost_usd_per_episode"]
    lines += ["## Cost accounting (per episode, cumulative to budget 25)", "",
              f"- LLM calls: {agg25['llm_calls_per_episode']:.1f} mean",
              f"- Prompt tokens: {agg25['prompt_tokens_per_episode']:.0f} mean"
              f"{' (estimated, chars/4)' if agg25['tokens_estimated'] else ''}",
              f"- Completion tokens: "
              f"{agg25['completion_tokens_per_episode']:.0f} mean",
              f"- Cost: {'$%.4f' % cost if cost is not None else 'n/a (model not in price table / mock)'} per episode",
              f"- Parse failures (total over run): "
              f"{agg25['parse_failures_total']}; fallbacks: "
              f"{agg25['fallbacks_total']}",
              "",
              f"Total wall time: {results['meta']['total_wall_s']:.1f} s. "
              "Full aggregates in results.json."]
    (HERE / f"{args.out_prefix}.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {args.out_prefix}.json / .md "
          f"({results['meta']['total_wall_s']:.1f} s total)")


if __name__ == "__main__":
    main()
