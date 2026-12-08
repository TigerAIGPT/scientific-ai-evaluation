"""
em_adaptive.py -- Phase 2: grid posterior, adaptive policies, scenario families.

Builds on em_env.py (Phase 1 prototype). Adds:

* A precomputed response table over the estimator grid (DEPTH_GRID x
  RES_GRID) for all 16 actions, so posterior updates and policy scoring are
  pure numpy -- no empymod calls inside the policy loop.
* `GridPosterior`: Bayesian posterior over the (depth, resistivity) grid
  under the same relative-Gaussian noise model used by `em_env.observe`.
  Provides the MAP estimate, posterior-mean estimate, entropy, and
  marginal credible intervals (for coverage / calibration).
* Two adaptive policies with the same `select(observations)` interface as
  the Phase 1 baselines:
    - `UncertaintySamplingPolicy`: pick the action whose predicted response
      has the largest variance under the current posterior (epistemic
      uncertainty of the forward prediction).
    - `GreedyInfoGainPolicy`: pick the action maximizing the expected
      reduction in posterior entropy, estimated by Monte Carlo over
      posterior samples of the target parameters.
* Scenario families with disjoint (depth, resistivity) bands for the
  leakage-control design: policies may be designed/tuned on train/dev and
  are evaluated on the doubly held-out test family.
"""

from __future__ import annotations

import numpy as np

from em_env import (ACTIONS, DEPTH_GRID, RES_GRID, Observation, Scenario,
                    forward)

N_DEPTH = len(DEPTH_GRID)
N_RES = len(RES_GRID)
N_CELLS = N_DEPTH * N_RES
N_ACTIONS = len(ACTIONS)

# ---------------------------------------------------------------------------
# Response table: forward response of every grid cell at every action.
# table[cell, action] with cell = depth_idx * N_RES + res_idx.
# ---------------------------------------------------------------------------
_TABLE: np.ndarray | None = None


def response_table() -> np.ndarray:
    """Complex response of each grid cell at each action (cached)."""
    global _TABLE
    if _TABLE is None:
        probe = Scenario(0.0, 0.0)
        offs = [a[0] for a in ACTIONS]
        frs = [a[1] for a in ACTIONS]
        table = np.empty((N_CELLS, N_ACTIONS), dtype=complex)
        for di, d in enumerate(DEPTH_GRID):
            for ri, r in enumerate(RES_GRID):
                depth, res = probe.depth_res(target_top=float(d),
                                             target_res=float(r))
                table[di * N_RES + ri] = forward(depth, res, offs, frs)
        _TABLE = table
    return _TABLE


# ---------------------------------------------------------------------------
# Grid posterior
# ---------------------------------------------------------------------------
class GridPosterior:
    """Posterior over the (depth, res) grid under relative-Gaussian noise.

    For an observation y of action a, the noise model in em_env.observe is
    complex Gaussian with per-component std noise_rel*|y_true|/sqrt(2).
    Using the observed magnitude as the scale (standard plug-in), the
    negative log-likelihood of grid cell theta is, up to a constant,

        chi2(theta) = sum_obs |table[theta, a] - y|^2 / (noise_rel^2 |y|^2)

    and the posterior is softmax(-chi2 / 2) under a uniform grid prior.
    The MAP cell therefore coincides with the Phase 1 grid-search estimator.
    """

    def __init__(self, noise_rel: float = 0.03):
        self.noise_rel = float(noise_rel)
        self.table = response_table()
        self.chi2 = np.zeros(N_CELLS)
        self.n_obs = 0

    # -- updates -----------------------------------------------------------
    def update(self, action_idx: int, value: complex) -> None:
        scale = (self.noise_rel * abs(value)) ** 2
        self.chi2 += np.abs(self.table[:, action_idx] - value) ** 2 / scale
        self.n_obs += 1

    def update_observation(self, obs: Observation) -> None:
        self.update(ACTIONS.index(obs.action), obs.value)

    # -- summaries ---------------------------------------------------------
    def probs(self) -> np.ndarray:
        z = -0.5 * (self.chi2 - self.chi2.min())
        w = np.exp(z)
        return w / w.sum()

    def entropy(self) -> float:
        p = self.probs()
        return float(-np.sum(p * np.log(np.maximum(p, 1e-300))))

    def map_cell(self) -> int:
        return int(np.argmin(self.chi2))

    def map_estimate(self) -> tuple[float, float]:
        di, ri = divmod(self.map_cell(), N_RES)
        return float(DEPTH_GRID[di]), float(RES_GRID[ri])

    def mean_depth(self) -> float:
        p = self.probs().reshape(N_DEPTH, N_RES)
        return float(np.sum(p.sum(axis=1) * DEPTH_GRID))

    def depth_interval(self, level: float = 0.90) -> tuple[float, float]:
        """Central credible interval for target depth from the marginal."""
        p = self.probs().reshape(N_DEPTH, N_RES).sum(axis=1)
        cdf = np.cumsum(p)
        alpha = (1.0 - level) / 2.0
        lo = DEPTH_GRID[min(int(np.searchsorted(cdf, alpha)), N_DEPTH - 1)]
        hi = DEPTH_GRID[min(int(np.searchsorted(cdf, 1.0 - alpha)), N_DEPTH - 1)]
        return float(lo), float(hi)

    def res_interval(self, level: float = 0.90) -> tuple[float, float]:
        """Central credible interval for target resistivity (marginal)."""
        p = self.probs().reshape(N_DEPTH, N_RES).sum(axis=0)
        cdf = np.cumsum(p)
        alpha = (1.0 - level) / 2.0
        lo = RES_GRID[min(int(np.searchsorted(cdf, alpha)), N_RES - 1)]
        hi = RES_GRID[min(int(np.searchsorted(cdf, 1.0 - alpha)), N_RES - 1)]
        return float(lo), float(hi)

    def predictive_variance(self) -> np.ndarray:
        """Per-action variance of the predicted response under the posterior.

        Var(z) = E|z|^2 - |E z|^2 over grid cells weighted by the posterior.
        This is the epistemic (parameter-uncertainty) part of the predictive
        spread; the observation-noise part is action-independent in scale
        only through |z|, and is not included.
        """
        p = self.probs()
        ez = p @ self.table                       # (n_actions,) complex
        ez2 = p @ (np.abs(self.table) ** 2)       # (n_actions,) real
        return np.maximum(ez2 - np.abs(ez) ** 2, 0.0)


def posterior_from_observations(observations: list[Observation],
                                noise_rel: float = 0.03) -> GridPosterior:
    """Build the posterior implied by a finished observation list."""
    post = GridPosterior(noise_rel=noise_rel)
    for obs in observations:
        post.update_observation(obs)
    return post


# ---------------------------------------------------------------------------
# Adaptive policies
# ---------------------------------------------------------------------------
class _PosteriorPolicy:
    """Base class: keeps an internal GridPosterior synced with observations."""

    def __init__(self, noise_rel: float = 0.03):
        self.posterior = GridPosterior(noise_rel=noise_rel)
        self._n_seen = 0

    def _sync(self, observations: list[Observation]) -> None:
        while self._n_seen < len(observations):
            self.posterior.update_observation(observations[self._n_seen])
            self._n_seen += 1


class UncertaintySamplingPolicy(_PosteriorPolicy):
    """Pick the action with maximum predictive variance under the posterior."""
    name = "uncertainty"

    def select(self, observations: list[Observation]):
        self._sync(observations)
        var = self.posterior.predictive_variance()
        return ACTIONS[int(np.argmax(var))]


class GreedyInfoGainPolicy(_PosteriorPolicy):
    """Greedy one-step information gain: maximize expected entropy reduction.

    For each candidate action, draw `n_mc` parameter samples from the
    current posterior, simulate the observation each would produce (with
    the environment's noise model), form the hypothetical updated
    posterior, and average its entropy. The action minimizing the expected
    posterior entropy (equivalently maximizing expected entropy reduction,
    since the current entropy is action-independent) is selected.
    """
    name = "info-gain"

    def __init__(self, rng: np.random.Generator, noise_rel: float = 0.03,
                 n_mc: int = 24):
        super().__init__(noise_rel=noise_rel)
        self.rng = rng
        self.n_mc = int(n_mc)

    def _hypothetical_entropy(self, action_idx: int, y: complex) -> float:
        scale = (self.posterior.noise_rel * abs(y)) ** 2
        chi2_new = self.posterior.chi2 + \
            np.abs(self.posterior.table[:, action_idx] - y) ** 2 / scale
        z = -0.5 * (chi2_new - chi2_new.min())
        w = np.exp(z)
        p = w / w.sum()
        return float(-np.sum(p * np.log(np.maximum(p, 1e-300))))

    def select(self, observations: list[Observation]):
        self._sync(observations)
        post = self.posterior
        p = post.probs()
        samples = self.rng.choice(N_CELLS, size=self.n_mc, p=p)
        best_action, best_exp_ent = 0, np.inf
        for a in range(N_ACTIONS):
            exp_ent = 0.0
            for th in samples:
                mu = post.table[th, a]
                sigma = post.noise_rel * abs(mu) / np.sqrt(2.0)
                y = mu + sigma * (self.rng.standard_normal()
                                  + 1j * self.rng.standard_normal())
                exp_ent += self._hypothetical_entropy(a, y)
            exp_ent /= self.n_mc
            if exp_ent < best_exp_ent:
                best_exp_ent, best_action = exp_ent, a
        return ACTIONS[best_action]


# ---------------------------------------------------------------------------
# Scenario families: disjoint (depth, resistivity) bands.
#
#   depth bands:  D1 = [25, 55] m     D2 = [55, 90] m
#   res bands:    R1 = [1, 7] ohm-m   R2 = [7, 20] ohm-m
#
#   train = D1 x R1   (policy design / tuning)
#   dev   = D1 x R2   (resistivity band held out vs train)
#   test  = D2 x R2   (depth AND resistivity bands held out vs train)
#
# The test family is the doubly held-out "hard corner" (deeper, weaker
# conductors -- the difficulty axis identified in the Phase 1 smoke run).
# ---------------------------------------------------------------------------
FAMILIES = {
    "train": {"depth": (25.0, 55.0), "res": (1.0, 7.0)},
    "dev":   {"depth": (25.0, 55.0), "res": (7.0, 20.0)},
    "test":  {"depth": (55.0, 90.0), "res": (7.0, 20.0)},
}


def generate_scenario_family(rng: np.random.Generator, family: str) -> Scenario:
    """Random target inside the family's (depth, res) bands."""
    spec = FAMILIES[family]
    d_lo, d_hi = spec["depth"]
    r_lo, r_hi = spec["res"]
    return Scenario(
        target_top=float(rng.uniform(d_lo, d_hi)),
        target_res=float(np.exp(rng.uniform(np.log(r_lo), np.log(r_hi)))),
    )
