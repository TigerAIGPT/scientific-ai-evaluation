"""
run_phase3.py -- Phase 3: sensitivity experiments for Paper A.

Reuses the Phase 2 protocol exactly (120 scenarios, seed 20261207,
matched noise/policy RNG streams 1000+i / 5000+i, single budget-25
trajectory scored at checkpoints {10, 15, 25}, grid-posterior MAP
estimates + 90% credible intervals). Four axes:

1. Noise level {1%, 3%, 10%} on the test family. The estimator and the
   adaptive policies are told the true noise level (it is an instrument
   property in this environment), so this axis isolates noise magnitude,
   not noise-model misspecification. The 3% row is reused from
   results_phase2.json rather than rerun.
2. Model mismatch: the DATA GENERATOR is perturbed (background
   resistivities x0.8 / x1.2; target thickness 8 m -> 6 m / 10 m; plus a
   combined x1.2 + 10 m stress case) while the estimator, the policies'
   internal posteriors and the response table keep the nominal model.
   Noise stays 3%. This is the "estimator is wrong" robustness test.
3. Dev-family contrast: the Phase 2 protocol on the dev family
   (D1 x R2: depth [25,55] m, res [7,20] ohm-m) at 3% noise, for the
   in-distribution vs doubly-held-out comparison.
4. Action histograms: action picks of UncertaintySampling and
   GreedyInfoGain logged across all episodes (test family, 3% noise,
   nominal generator), with an early (steps 1-10) / late (steps 11-25)
   split. This run also serves as a reproduction check of Phase 2:
   its aggregates for the two adaptive policies are diffed against
   results_phase2.json.

Outputs: results_phase3.json (written incrementally after each axis)
and results_phase3.md. Use --quick for a small validation run
(8 scenarios, *_quick outputs, compared against results_phase2_quick).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from em_env import (ACTIONS, AIR_RES, BASEMENT_RES, FREQS, HOST_RES,
                    OFFSETS, TARGET_THICK, WEATHERED_RES, WEATHERED_THICK,
                    FixedGridPolicy, Observation, RandomPolicy, forward)
from em_adaptive import (GreedyInfoGainPolicy, GridPosterior,
                         UncertaintySamplingPolicy,
                         generate_scenario_family)
from run_phase2 import POLICY_NAMES, aggregate

HERE = Path(__file__).resolve().parent
BUDGETS = [10, 15, 25]
SEED = 20261207
NOMINAL_NOISE = 0.03
N_ACTIONS = len(ACTIONS)


# ---------------------------------------------------------------------------
# Policies with a configurable noise level (run_phase2.make_policy fixes
# noise at the Phase 2 global; the logic is otherwise identical).
# ---------------------------------------------------------------------------
def make_policy(name: str, rng_policy: np.random.Generator, noise_rel: float):
    if name == "random":
        return RandomPolicy(rng_policy)
    if name == "fixed-grid":
        return FixedGridPolicy()
    if name == "uncertainty":
        return UncertaintySamplingPolicy(noise_rel=noise_rel)
    if name == "info-gain":
        return GreedyInfoGainPolicy(rng_policy, noise_rel=noise_rel)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Observation functions. `observe_nominal` reproduces em_env.observe
# exactly (same forward call, same real-then-imag noise draw order);
# `make_observe_perturbed` changes only the data-generating earth.
# ---------------------------------------------------------------------------
def observe_nominal(scenario, action, rng, noise_rel):
    off, fr = action
    depth, res = scenario.depth_res()
    true_val = forward(depth, res, [off], [fr])[0]
    sigma = noise_rel * abs(true_val) / np.sqrt(2.0)
    return true_val + sigma * (rng.standard_normal()
                              + 1j * rng.standard_normal())


def make_observe_perturbed(bg_scale: float = 1.0,
                           target_thick: float = TARGET_THICK):
    def obs_fn(scenario, action, rng, noise_rel):
        off, fr = action
        depth = [0.0, WEATHERED_THICK, scenario.target_top,
                 scenario.target_top + target_thick]
        res = [AIR_RES, WEATHERED_RES * bg_scale, HOST_RES * bg_scale,
               scenario.target_res, BASEMENT_RES * bg_scale]
        true_val = forward(depth, res, [off], [fr])[0]
        sigma = noise_rel * abs(true_val) / np.sqrt(2.0)
        return true_val + sigma * (rng.standard_normal()
                                  + 1j * rng.standard_normal())
    return obs_fn


# ---------------------------------------------------------------------------
# Episode runner: Phase 2 checkpoint protocol with a pluggable observer
# and estimator noise level; optionally logs the action sequence.
# ---------------------------------------------------------------------------
def run_episode(scenario, policy, rng_noise, observe_fn, obs_noise,
                est_noise, log_actions=False):
    observations: list[Observation] = []
    posterior = GridPosterior(noise_rel=est_noise)
    out = {}
    actions_taken: list[int] = []
    t0 = time.time()
    for step in range(1, max(BUDGETS) + 1):
        action = policy.select(observations)
        value = observe_fn(scenario, action, rng_noise, obs_noise)
        obs = Observation(action=action, value=value)
        observations.append(obs)
        if log_actions:
            actions_taken.append(ACTIONS.index(action))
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
    return out, actions_taken


def run_condition(scenarios, observe_fn, obs_noise, est_noise,
                  policy_names=POLICY_NAMES, hist_policies=()):
    """Run all policies over `scenarios` with matched RNG streams."""
    results = {}
    histograms = {}
    for name in policy_names:
        per_budget = {b: [] for b in BUDGETS}
        hist = np.zeros(N_ACTIONS, dtype=int)
        hist_early = np.zeros(N_ACTIONS, dtype=int)
        hist_late = np.zeros(N_ACTIONS, dtype=int)
        for i, scen in enumerate(scenarios):
            rng_noise = np.random.default_rng(1000 + i)
            rng_policy = np.random.default_rng(5000 + i)
            policy = make_policy(name, rng_policy, est_noise)
            ep, actions = run_episode(
                scen, policy, rng_noise, observe_fn, obs_noise, est_noise,
                log_actions=name in hist_policies)
            for b in BUDGETS:
                per_budget[b].append(ep[b])
            if name in hist_policies:
                for s_idx, a_idx in enumerate(actions):
                    hist[a_idx] += 1
                    if s_idx < BUDGETS[0]:
                        hist_early[a_idx] += 1
                    else:
                        hist_late[a_idx] += 1
        results[name] = {str(b): aggregate(per_budget[b]) for b in BUDGETS}
        if name in hist_policies:
            total = int(hist.sum())
            order = np.argsort(-hist)
            histograms[name] = {
                "n_picks": total,
                "counts": hist.tolist(),
                "share": (hist / total).tolist(),
                "early_counts": hist_early.tolist(),
                "late_counts": hist_late.tolist(),
                "n_distinct_actions": int(np.sum(hist > 0)),
                "top_actions": [
                    {"action_idx": int(a),
                     "offset_m": ACTIONS[int(a)][0],
                     "freq_hz": ACTIONS[int(a)][1],
                     "count": int(hist[a]),
                     "share": float(hist[a] / total)}
                    for a in order[:3]],
            }
    return results, histograms


def get_scenarios(family: str, n: int):
    rng = np.random.default_rng(SEED)
    return [generate_scenario_family(rng, family) for _ in range(n)]


def load_phase2_baseline(n_scen: int, suffix: str):
    """Phase 2 aggregates for the matching run size, or None."""
    path = HERE / f"results_phase2{suffix}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if d["meta"]["n_scenarios"] != n_scen:
        return None
    return d["policies"]


def reproduction_check(new: dict, baseline: dict, policies) -> dict:
    """Max abs diff of headline aggregates vs the Phase 2 file."""
    keys = [("depth_error", "mean"), ("depth_error", "median"),
            ("res_factor_error", "mean")]
    max_diff, worst = 0.0, None
    for name in policies:
        for b in BUDGETS:
            old, newr = baseline[name][str(b)], new[name][str(b)]
            for k1, k2 in keys:
                diff = abs(old[k1][k2] - newr[k1][k2])
                if diff > max_diff:
                    max_diff, worst = diff, f"{name} B={b} {k1}.{k2}"
            for k in ("depth_coverage90", "res_coverage90"):
                diff = abs(old[k] - newr[k])
                if diff > max_diff:
                    max_diff, worst = diff, f"{name} B={b} {k}"
    return {"max_abs_diff": float(max_diff), "worst_entry": worst}


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def policy_table(pols: dict, budget: int) -> list[str]:
    lines = [f"#### Budget = {budget} measurements", "",
             "| Policy | Depth err mean (m) | Depth err median (m) | "
             "Post-mean depth err (m) | Res factor err (×) | "
             "Depth coverage@90% | Res coverage@90% | "
             "Mean 90% depth-interval width (m) |",
             "|---|---|---|---|---|---|---|---|"]
    for name in POLICY_NAMES:
        if name not in pols:
            continue
        r = pols[name][str(budget)]
        lines.append(
            f"| {name} | {r['depth_error']['mean']:.2f} | "
            f"{r['depth_error']['median']:.2f} | "
            f"{r['postmean_depth_error']['mean']:.2f} | "
            f"{r['res_factor_error']['mean']:.2f} | "
            f"{r['depth_coverage90']:.2f} | "
            f"{r['res_coverage90']:.2f} | "
            f"{r['depth_interval_width']['mean']:.1f} |")
    lines.append("")
    return lines


def edge_stats(pols: dict, budget: int = 25) -> dict:
    ig = pols["info-gain"][str(budget)]["depth_error"]["mean"]
    rnd = pols["random"][str(budget)]["depth_error"]["mean"]
    fg = pols["fixed-grid"][str(budget)]["depth_error"]["mean"]
    return {"info_gain": ig, "random": rnd, "fixed_grid": fg,
            "edge_vs_random": (rnd - ig) / rnd,
            "edge_vs_best_baseline": (min(rnd, fg) - ig) / min(rnd, fg)}


def write_markdown(res: dict, path: Path) -> None:
    m = res["meta"]
    L = ["# Phase 3 results — sensitivity: noise, model mismatch, "
         "dev-family contrast, action histograms", "",
         f"Protocol: Phase 2 exactly — {m['n_scenarios']} scenarios per "
         f"family, seed {SEED}, matched noise/policy RNG streams "
         "(1000+i / 5000+i), one budget-25 trajectory per "
         "(scenario, policy) scored at checkpoints {10, 15, 25}; MAP "
         "estimates and 90% credible intervals from the grid posterior.",
         "",
         "- **Noise axis**: test family; the estimator and adaptive "
         "policies are told the true noise level (an instrument "
         "property here), isolating noise magnitude. The 3% condition "
         "is the Phase 2 baseline, reused from results_phase2.json.",
         "- **Mismatch axis**: only the data generator is perturbed; "
         "the estimator / response table / policy posteriors keep the "
         "nominal earth (background 80/300/1000 Ω·m, target thickness "
         "8 m) and 3% noise.",
         "- **Dev axis**: dev family = depth [25, 55] m × resistivity "
         "[7, 20] Ω·m (depth band shared with train, resistivity band "
         "held out) at 3% noise, vs the doubly held-out test family.",
         "- **Histograms**: test family, 3% noise, nominal generator; "
         "all action picks over all episodes and steps.",
         ""]

    # ---- headline findings (computed from the numbers) ----------------
    L += ["## Headline findings", ""]
    f = res["findings"]
    for s in f:
        L.append(f"- {s}")
    L.append("")

    # ---- Axis 1: noise -------------------------------------------------
    L += ["## Axis 1 — Noise level (test family)", ""]
    for key, label in [("0.01", "1%"), ("0.03", "3% (Phase 2 baseline)"),
                       ("0.10", "10%")]:
        L += [f"### Noise = {label}", ""]
        for b in BUDGETS:
            L += policy_table(res["noise"][key], b)

    # ---- Axis 2: mismatch ----------------------------------------------
    L += ["## Axis 2 — Model mismatch (test family, 3% noise, nominal "
          "estimator)", ""]
    mm_labels = [
        ("bg_x0.8", "Background resistivities ×0.8 (64 / 240 / 800 Ω·m)"),
        ("bg_x1.2", "Background resistivities ×1.2 (96 / 360 / 1200 Ω·m)"),
        ("thick_6m", "Target thickness 8 m → 6 m"),
        ("thick_10m", "Target thickness 8 m → 10 m"),
        ("combined_bg_x1.2_thick_10m",
         "Combined: background ×1.2 AND thickness 10 m"),
    ]
    for key, label in mm_labels:
        L += [f"### Mismatch: {label}", ""]
        for b in BUDGETS:
            L += policy_table(res["mismatch"][key], b)
    L += ["### Edge survival at budget 25 (mean depth error)", "",
          "| Condition | Info-gain (m) | Random (m) | Fixed-grid (m) | "
          "Edge vs random | Survival vs nominal edge | Info-gain depth "
          "coverage@90% | Info-gain res coverage@90% |",
          "|---|---|---|---|---|---|---|---|"]
    nom = edge_stats(res["noise"]["0.03"])
    rows = [("nominal (Phase 2)", res["noise"]["0.03"])]
    rows += [(label, res["mismatch"][key]) for key, label in mm_labels]
    for label, pols in rows:
        e = edge_stats(pols)
        ig25 = pols["info-gain"]["25"]
        L.append(
            f"| {label} | {e['info_gain']:.2f} | {e['random']:.2f} | "
            f"{e['fixed_grid']:.2f} | {e['edge_vs_random']:.1%} | "
            f"{e['edge_vs_random'] / nom['edge_vs_random']:.1%} | "
            f"{ig25['depth_coverage90']:.2f} | "
            f"{ig25['res_coverage90']:.2f} |")
    L.append("")

    # ---- Axis 3: dev ----------------------------------------------------
    L += ["## Axis 3 — Dev family (D1×R2) at 3% noise", ""]
    for b in BUDGETS:
        L += policy_table(res["dev_family"], b)
    L += ["Dev vs test at budget 25 (mean depth error, m): "
          + "; ".join(
              f"{name}: dev "
              f"{res['dev_family'][name]['25']['depth_error']['mean']:.2f}"
              f" vs test "
              f"{res['noise']['0.03'][name]['25']['depth_error']['mean']:.2f}"
              for name in POLICY_NAMES), ""]

    # ---- Axis 4: histograms ---------------------------------------------
    L += ["## Axis 4 — Action histograms (test family, 3% noise)", "",
          "Action index = freq-major order of `em_env.ACTIONS` "
          "(offset, freq). Counts over all episodes × 25 steps.", "",
          "| # | Offset (m) | Freq (Hz) | Uncertainty count | "
          "Uncertainty share | Info-gain count | Info-gain share |",
          "|---|---|---|---|---|---|---|"]
    hu = res["histograms"]["uncertainty"]
    hi = res["histograms"]["info-gain"]
    for a_idx, (off, fr) in enumerate(ACTIONS):
        L.append(f"| {a_idx} | {off:.0f} | {fr:.0f} | "
                 f"{hu['counts'][a_idx]} | {hu['share'][a_idx]:.1%} | "
                 f"{hi['counts'][a_idx]} | {hi['share'][a_idx]:.1%} |")
    L.append("")
    for name, h in [("uncertainty", hu), ("info-gain", hi)]:
        tops = "; ".join(
            f"({t['offset_m']:.0f} m, {t['freq_hz']:.0f} Hz) "
            f"{t['share']:.1%}" for t in h["top_actions"])
        L.append(f"- **{name}**: {h['n_picks']} picks over "
                 f"{h['n_distinct_actions']} distinct actions; "
                 f"top-3: {tops}.")
    L.append("")

    # ---- reproduction check ---------------------------------------------
    rc = res["reproduction_check"]
    L += ["## Reproduction check", "",
          f"Histogram run (uncertainty + info-gain, nominal test family) "
          f"vs Phase 2 file: max abs diff over headline aggregates = "
          f"{rc['max_abs_diff']:.2e} (worst entry: {rc['worst_entry']}).",
          "",
          f"Total wall time: {res['meta']['total_wall_s']:.1f} s. Full "
          "aggregates (incl. std, interval widths, early/late histogram "
          "splits) in results_phase3.json."]
    path.write_text("\n".join(L) + "\n")


def compute_findings(res: dict) -> list[str]:
    out = []
    n3 = res["noise"]["0.03"]
    e_nom = edge_stats(n3)
    # Noise axis
    for key, label in [("0.01", "1%"), ("0.10", "10%")]:
        e = edge_stats(res["noise"][key])
        ig = res["noise"][key]["info-gain"]["25"]
        out.append(
            f"Noise {label}: info-gain mean depth error at B=25 is "
            f"{e['info_gain']:.2f} m vs random {e['random']:.2f} m "
            f"(edge vs random {e['edge_vs_random']:.0%}); info-gain "
            f"depth coverage@90% {ig['depth_coverage90']:.2f}, res "
            f"coverage@90% {ig['res_coverage90']:.2f}. At B=10 info-gain "
            f"is {res['noise'][key]['info-gain']['10']['depth_error']['mean']:.2f} m "
            f"vs random-at-B=25 {e['random']:.2f} m.")
    # Mismatch axis
    for key, label in [("bg_x0.8", "background ×0.8"),
                       ("bg_x1.2", "background ×1.2"),
                       ("thick_6m", "thickness 6 m"),
                       ("thick_10m", "thickness 10 m"),
                       ("combined_bg_x1.2_thick_10m",
                        "combined ×1.2 + 10 m")]:
        e = edge_stats(res["mismatch"][key])
        ig = res["mismatch"][key]["info-gain"]["25"]
        nom_ig = n3["info-gain"]["25"]
        out.append(
            f"Mismatch {label}: info-gain {e['info_gain']:.2f} m vs "
            f"random {e['random']:.2f} m at B=25 — edge vs random "
            f"{e['edge_vs_random']:.0%} (nominal "
            f"{e_nom['edge_vs_random']:.0%}), i.e. "
            f"{e['edge_vs_random'] / e_nom['edge_vs_random']:.0%} of the "
            f"nominal edge survives; info-gain depth coverage@90% "
            f"{ig['depth_coverage90']:.2f} (nominal "
            f"{nom_ig['depth_coverage90']:.2f}), res coverage@90% "
            f"{ig['res_coverage90']:.2f} (nominal "
            f"{nom_ig['res_coverage90']:.2f}).")
    # Dev axis
    e_dev = edge_stats(res["dev_family"])
    out.append(
        f"Dev family (in-distribution depth band): info-gain "
        f"{e_dev['info_gain']:.2f} m vs random {e_dev['random']:.2f} m "
        f"at B=25 (edge {e_dev['edge_vs_random']:.0%}), vs test family "
        f"{e_nom['info_gain']:.2f} m / {e_nom['random']:.2f} m — the "
        "info-gain advantage is not an artifact of the held-out corner.")
    # Histograms
    for name in ("uncertainty", "info-gain"):
        h = res["histograms"][name]
        t = h["top_actions"][0]
        early_top = int(np.argmax(h["early_counts"]))
        late_top = int(np.argmax(h["late_counts"]))
        out.append(
            f"Histogram {name}: top action is "
            f"({t['offset_m']:.0f} m, {t['freq_hz']:.0f} Hz) with "
            f"{t['share']:.1%} of {h['n_picks']} picks; "
            f"{h['n_distinct_actions']}/16 actions used; most-picked "
            f"action early (steps 1–10) = idx {early_top} "
            f"({ACTIONS[early_top][0]:.0f} m, "
            f"{ACTIONS[early_top][1]:.0f} Hz), late (steps 11–25) = "
            f"idx {late_top} ({ACTIONS[late_top][0]:.0f} m, "
            f"{ACTIONS[late_top][1]:.0f} Hz).")
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small validation run (8 scenarios)")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--report-only", action="store_true",
                    help="regenerate the .md from an existing .json")
    args = ap.parse_args()
    n_scen = 8 if args.quick else args.n
    suffix = "_quick" if args.quick else ""
    json_path = HERE / f"results_phase3{suffix}.json"
    md_path = HERE / f"results_phase3{suffix}.md"

    if args.report_only:
        res = json.loads(json_path.read_text())
        write_markdown(res, md_path)
        print(f"Regenerated {md_path.name} from {json_path.name}")
        return

    test_scen = get_scenarios("test", n_scen)
    dev_scen = get_scenarios("dev", n_scen)
    baseline = load_phase2_baseline(n_scen, suffix)

    results = {"meta": {
        "experiment": "Phase 3 sensitivity: noise / model mismatch / "
                      "dev-family contrast / action histograms",
        "n_scenarios": n_scen, "budgets": BUDGETS, "seed": SEED,
        "policies": POLICY_NAMES,
        "note": "Phase 2 protocol; noise axis tells the estimator the "
                "true noise level; mismatch perturbs only the data "
                "generator; 3% test-family row reused from Phase 2.",
    }, "noise": {}, "mismatch": {}, "dev_family": {}, "histograms": {},
        "reproduction_check": {}}
    t_all = time.time()

    def dump():
        results["meta"]["total_wall_s"] = time.time() - t_all
        json_path.write_text(json.dumps(results, indent=2))

    # ---- Axis 1: noise ------------------------------------------------
    if baseline is not None:
        results["noise"]["0.03"] = baseline
        print("[noise] 3% reused from Phase 2 file")
    else:
        pols, _ = run_condition(test_scen, observe_nominal,
                                NOMINAL_NOISE, NOMINAL_NOISE)
        results["noise"]["0.03"] = pols
        print("[noise] 3% rerun (no matching Phase 2 file)")
    for noise in (0.01, 0.10):
        t0 = time.time()
        pols, _ = run_condition(test_scen, observe_nominal, noise, noise)
        results["noise"][f"{noise:.2f}"] = pols
        r = pols["info-gain"]["25"]
        print(f"[noise {noise:.0%}] info-gain B=25 depth err "
              f"{r['depth_error']['mean']:.2f} m "
              f"({time.time() - t0:.1f} s)")
        dump()

    # ---- Axis 2: model mismatch ---------------------------------------
    mm_defs = [
        ("bg_x0.8", dict(bg_scale=0.8)),
        ("bg_x1.2", dict(bg_scale=1.2)),
        ("thick_6m", dict(target_thick=6.0)),
        ("thick_10m", dict(target_thick=10.0)),
        ("combined_bg_x1.2_thick_10m",
         dict(bg_scale=1.2, target_thick=10.0)),
    ]
    for key, kw in mm_defs:
        t0 = time.time()
        obs_fn = make_observe_perturbed(**kw)
        pols, _ = run_condition(test_scen, obs_fn, NOMINAL_NOISE,
                                NOMINAL_NOISE)
        results["mismatch"][key] = pols
        r = pols["info-gain"]["25"]
        print(f"[mismatch {key}] info-gain B=25 depth err "
              f"{r['depth_error']['mean']:.2f} m, depth coverage "
              f"{r['depth_coverage90']:.2f} ({time.time() - t0:.1f} s)")
        dump()

    # ---- Axis 3: dev family -------------------------------------------
    t0 = time.time()
    pols, _ = run_condition(dev_scen, observe_nominal, NOMINAL_NOISE,
                            NOMINAL_NOISE)
    results["dev_family"] = pols
    r = pols["info-gain"]["25"]
    print(f"[dev] info-gain B=25 depth err {r['depth_error']['mean']:.2f} m "
          f"({time.time() - t0:.1f} s)")
    dump()

    # ---- Axis 4: histograms + reproduction check -----------------------
    t0 = time.time()
    pols, hists = run_condition(
        test_scen, observe_nominal, NOMINAL_NOISE, NOMINAL_NOISE,
        policy_names=["uncertainty", "info-gain"],
        hist_policies=("uncertainty", "info-gain"))
    results["histograms"] = hists
    if baseline is not None:
        results["reproduction_check"] = reproduction_check(
            pols, baseline, ["uncertainty", "info-gain"])
        print(f"[histograms] reproduction max abs diff vs Phase 2: "
              f"{results['reproduction_check']['max_abs_diff']:.2e} "
              f"({time.time() - t0:.1f} s)")
    else:
        results["reproduction_check"] = {
            "max_abs_diff": None, "worst_entry": "no Phase 2 baseline"}
        print(f"[histograms] done ({time.time() - t0:.1f} s)")
    dump()

    results["findings"] = compute_findings(results)
    dump()
    write_markdown(results, md_path)
    print(f"\nWrote {json_path.name} / {md_path.name} "
          f"({results['meta']['total_wall_s']:.1f} s total)")
    for s in results["findings"]:
        print(" -", s)


if __name__ == "__main__":
    main()
