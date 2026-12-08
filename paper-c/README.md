# Paper C — An LLM agent as an acquisition policy

The LLM policy runs in Paper A's environment under the **identical**
protocol as Paper A's Phase 2 (same held-out test family, same scenario
seed 20261207, same budgets {10, 15, 25}, same 3% noise and matched
per-scenario noise streams), so its numbers are directly comparable with
`../paper-a/results/results_phase2.json`. This folder therefore imports
Paper A's modules — keep `paper-a/` and `paper-c/` side by side, as in this
repository (the scripts add `../paper-a` to `sys.path` themselves).

## Layout

- `llm_policy.py` — the LLM agent policy and the three backends
  (`mock`, `openai`, `anthropic`). The Anthropic backend talks to
  `https://api.anthropic.com/v1/messages` with the key taken from the
  `ANTHROPIC_API_KEY` environment variable; the OpenAI backend likewise
  uses `OPENAI_API_KEY`. No key is stored in code.
- `prompt_template.txt` — the exact prompt template used for every call
  (its SHA-256 is recorded in the results metadata).
- `run_paper_c.py` — the experiment runner, with per-episode accounting of
  LLM calls, prompt/completion tokens, parse failures, fallbacks, and USD
  cost.
- `paired_stats_vs_random.py` — paired comparison of the LLM policy against
  the random baseline on the 120 shared scenarios (paired bootstrap 95% CIs
  and Wilcoxon signed-rank tests per budget).

## How to run

```bash
pip install numpy scipy        # Paper A additionally needs empymod
python run_paper_c.py --backend mock --n 8                 # free pipeline dry-run
export ANTHROPIC_API_KEY=...                               # your own key
python run_paper_c.py --backend anthropic --model claude-sonnet-5 --full
python paired_stats_vs_random.py                           # after a full run
```

Outputs are `results.json` / `results.md` in this folder (the metadata
records backend, model, and prompt hash; mock runs are flagged as pipeline
validation only).

## Cost warning

Real backends cost real money. The published full run — 120 scenarios,
`claude-sonnet-5`, `max_tokens=1024` — cost **≈ US$40** in API charges
(US$39.75 measured). Pilot first with `--n 8` or `--n 30`.

## Results in this release

`results/results_full_run.json` is the full 120-scenario run behind the
paper (LLM depth error 17.13 / 12.92 / 12.80 m at budgets 10/15/25, vs
19.30 / 16.20 / 11.20 m for the random baseline and 6.36 / 5.28 / 4.33 m for
information gain in Paper A). `results/paired_stats_vs_random.json` holds
the paired bootstrap / Wilcoxon output.
