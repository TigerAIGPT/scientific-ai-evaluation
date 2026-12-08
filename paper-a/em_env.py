"""
em_env.py -- Prototype environment for sequential geophysical measurement
selection: benchmarking acquisition policies for EM anomaly localization.

Setting
-------
A 1D layered earth contains one conductive target layer at unknown depth
and resistivity. An agent sequentially picks frequency-domain EM (FDEM)
sounding configurations -- a source-receiver offset and a frequency -- each
costing 1 budget unit. Observations are noisy vertical-magnetic-field
responses computed with empymod (vertical magnetic dipole source/receiver).
After the budget is spent, an estimator localizes the target; the score is
the depth (and resistivity) error of the estimate.

This is a *prototype*: the background structure (weathered layer, host,
basement, target thickness) is known to the estimator; only the target's
top depth and resistivity are unknown. See STATUS.md for limitations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import empymod

# --------------------------------------------------------------------------
# Fixed survey design / earth structure (prototype constants)
# --------------------------------------------------------------------------
OFFSETS = [10.0, 20.0, 40.0, 80.0]              # source-receiver offsets [m]
FREQS = [100.0, 400.0, 1600.0, 6400.0]          # frequencies [Hz]
ACTIONS = [(off, fr) for fr in FREQS for off in OFFSETS]  # 16 configurations

WEATHERED_THICK = 15.0     # top layer thickness [m]
WEATHERED_RES = 80.0       # top layer resistivity [ohm-m]
HOST_RES = 300.0           # host rock resistivity [ohm-m]
TARGET_THICK = 8.0         # target layer thickness [m] (known, for now)
BASEMENT_RES = 1000.0      # basement resistivity [ohm-m]
AIR_RES = 1e8              # empymod convention: res[0] is the air half-space

# Estimator search grids
DEPTH_GRID = np.arange(20.0, 95.0, 5.0)          # candidate target-top depths
RES_GRID = np.geomspace(1.0, 30.0, 8)            # candidate target resistivities


# --------------------------------------------------------------------------
# Scenario
# --------------------------------------------------------------------------
@dataclass
class Scenario:
    """One synthetic earth: a conductive target layer in a known background."""
    target_top: float        # depth to top of target layer [m]
    target_res: float        # target resistivity [ohm-m]

    def depth_res(self, target_top=None, target_res=None):
        """empymod (depth, res) lists for this scenario (or a candidate)."""
        tt = self.target_top if target_top is None else target_top
        tr = self.target_res if target_res is None else target_res
        depth = [0.0, WEATHERED_THICK, tt, tt + TARGET_THICK]
        res = [AIR_RES, WEATHERED_RES, HOST_RES, tr, BASEMENT_RES]
        return depth, res


def generate_scenario(rng: np.random.Generator) -> Scenario:
    """Random target: top depth ~ U[25, 90] m, resistivity ~ logU[1, 20] ohm-m."""
    return Scenario(
        target_top=float(rng.uniform(25.0, 90.0)),
        target_res=float(np.exp(rng.uniform(np.log(1.0), np.log(20.0)))),
    )


# --------------------------------------------------------------------------
# Forward model + observation
# --------------------------------------------------------------------------
_SRC = [0, 0, 0, 0, 90]  # vertical magnetic dipole at the surface


def forward(depth, res, offsets, freqs) -> np.ndarray:
    """Complex Hz response for paired (offset, freq) measurements.

    offsets / freqs are equal-length sequences describing individual
    measurements; calls are grouped by frequency for efficiency.
    Returns a complex array aligned with the input order.
    """
    offsets = np.asarray(offsets, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    out = np.empty(len(offsets), dtype=complex)
    for fr in np.unique(freqs):
        idx = np.where(freqs == fr)[0]
        rec = [list(offsets[idx]), [0.0] * len(idx), 0, 0, 90]
        vals = np.asarray(empymod.bipole(
            src=_SRC, rec=rec, depth=depth, res=res,
            freqtime=[float(fr)], msrc=True, mrec=True, verb=0,
        )).ravel()
        out[idx] = vals
    return out


def observe(scenario: Scenario, action, rng: np.random.Generator,
            noise_rel: float = 0.03) -> complex:
    """One noisy measurement of `scenario` at (offset, freq) = action.

    Noise is relative complex Gaussian: std = noise_rel * |response|,
    split equally between the real and imaginary parts.
    """
    off, fr = action
    depth, res = scenario.depth_res()
    true_val = forward(depth, res, [off], [fr])[0]
    sigma = noise_rel * abs(true_val) / np.sqrt(2.0)
    noise = sigma * (rng.standard_normal() + 1j * rng.standard_normal())
    return true_val + noise


# --------------------------------------------------------------------------
# Estimator: coarse grid search over (target depth, target resistivity)
# --------------------------------------------------------------------------
@dataclass
class Observation:
    action: tuple            # (offset, freq)
    value: complex           # noisy measured response


def estimate(observations: list[Observation]) -> tuple[float, float]:
    """Grid-search (depth, res) minimizing the relative squared misfit."""
    offs = [o.action[0] for o in observations]
    frs = [o.action[1] for o in observations]
    vals = np.array([o.value for o in observations])
    weights = 1.0 / np.maximum(np.abs(vals), 1e-30) ** 2

    probe = Scenario(0.0, 0.0)  # only used for its depth_res() builder
    best, best_misfit = None, np.inf
    for d in DEPTH_GRID:
        for r in RES_GRID:
            depth, res = probe.depth_res(target_top=float(d), target_res=float(r))
            model = forward(depth, res, offs, frs)
            misfit = float(np.sum(weights * np.abs(model - vals) ** 2))
            if misfit < best_misfit:
                best_misfit, best = misfit, (float(d), float(r))
    return best


# --------------------------------------------------------------------------
# Baseline policies
# --------------------------------------------------------------------------
class RandomPolicy:
    """Uniform random action selection (with replacement)."""
    name = "random"

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def select(self, observations: list[Observation]):
        return ACTIONS[int(self.rng.integers(len(ACTIONS)))]


class FixedGridPolicy:
    """Predefined survey sequence: mid frequencies first, offsets ascending,
    then the remaining frequencies; cycles if the budget exceeds the list."""
    name = "fixed-grid"

    def __init__(self):
        order_freqs = [400.0, 1600.0, 100.0, 6400.0]
        self.sequence = [(off, fr) for fr in order_freqs for off in OFFSETS]
        self.step = 0

    def select(self, observations: list[Observation]):
        action = self.sequence[self.step % len(self.sequence)]
        self.step += 1
        return action


# --------------------------------------------------------------------------
# Episode runner
# --------------------------------------------------------------------------
@dataclass
class EpisodeResult:
    scenario: Scenario
    est_depth: float
    est_res: float
    n_measurements: int

    @property
    def depth_error(self) -> float:
        return abs(self.est_depth - self.scenario.target_top)

    @property
    def res_factor_error(self) -> float:
        """Multiplicative resistivity error (>= 1, symmetric in log space)."""
        return float(np.exp(abs(np.log(self.est_res / self.scenario.target_res))))


def run_episode(scenario: Scenario, policy, budget: int,
                rng: np.random.Generator, noise_rel: float = 0.03) -> EpisodeResult:
    """Spend `budget` measurements under `policy`, then estimate the target."""
    observations: list[Observation] = []
    for _ in range(budget):
        action = policy.select(observations)
        value = observe(scenario, action, rng, noise_rel=noise_rel)
        observations.append(Observation(action=action, value=value))
    est_depth, est_res = estimate(observations)
    return EpisodeResult(scenario, est_depth, est_res, len(observations))
