"""The eight-state model: a recruit's first season and a longer spell out.

Added because the five-state fit's one-step-ahead predictions on the NE and SD
data over-predicted how long recruits stay and how often long-lapsed hunters
return. These tests check that the extension nests the five-state model
exactly, that its matrices are proper, and that it recovers first-season and
time-out effects -- which the five-state model, fitted to the same data, cannot
absorb.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from pradel_jax.models import multistate_fit as F
from pradel_jax.models.multistate import (
    N_STATES,
    N_STATES_EXTENDED,
    OBS_NONE,
    OBS_TIER1,
    OBS_TIER2,
    STATE_NEW,
    STATE_OUT,
    STATE_TIER1,
    STATE_TIER1_NEW,
    STATE_TIER2,
    STATE_TIER2_NEW,
    conditional_log_likelihood,
)

YEARS = np.arange(2016, 2026)
N_INTERVALS = len(YEARS) - 1
FIRST_TIER2_YEAR = 2021
BASE = {
    "out_tier1": -1.0,
    "out_tier1_post": -0.9,
    "out_tier2": -0.6,
    "ret": -1.6,
    "cease": -2.4,
    "to_tier2": -1.6,
    "switch_up": -2.2,
    "switch_down": -0.5,
}
STEADY_ENTRY = {
    f"entry_{t}": float(np.log(1 / (N_INTERVALS - t)) - np.log1p(-1 / (N_INTERVALS - t)))
    for t in range(N_INTERVALS - 1)
}
SHIFTS = {"out_novice": 0.9, "cease_novice": 0.6, "ret_recent": 1.3}
LOADINGS = {"out": -1.2, "ret": 1.0, "to_tier2": 0.6, "switch_up": 0.4, "switch_down": -0.4}
INITIAL = np.array([0.35, 0.5, 0.0, 0.15, 0.0])  # NEW, TIER1, -, OUT, -
TRUTH = {
    **STEADY_ENTRY,
    **BASE,
    **SHIFTS,
    "initial_new": float(np.log(0.35 / 0.5)),
    "initial_out": float(np.log(0.15 / 0.5)),
    **{f"avidity_{k}": v for k, v in LOADINGS.items()},
}


def _code(states):
    tier1 = (states == STATE_TIER1) | (states == STATE_TIER1_NEW)
    tier2 = (states == STATE_TIER2) | (states == STATE_TIER2_NEW)
    return np.where(tier1, OBS_TIER1, np.where(tier2, OBS_TIER2, OBS_NONE)).astype(np.int32)


def test_with_no_shifts_it_is_the_five_state_model():
    """Zero shifts make the new states copies of old ones, so every history
    has the five-state likelihood -- the extension nests the old model."""
    rng = np.random.default_rng(0)
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    mortality = jnp.full((1, N_INTERVALS), 0.01)
    params = {k: jnp.asarray(v) for k, v in {**STEADY_ENTRY, **BASE}.items()}
    five = F.transition_matrices(params, mortality, avail, era)[0]
    zero = dict(params, out_novice=0.0, cease_novice=0.0, ret_recent=0.0)
    eight = F.transition_matrices(zero, mortality, avail, era)[0]
    assert eight.shape[-1] == N_STATES_EXTENDED
    for _ in range(200):
        history = rng.integers(0, 3, size=len(YEARS)).astype(np.int32)
        if history.max() == 0:
            continue
        a = conditional_log_likelihood(jnp.asarray(history), five, jnp.asarray(INITIAL))
        b = conditional_log_likelihood(
            jnp.asarray(history), eight, F.extend_initial(jnp.asarray(INITIAL))
        )
        if np.isfinite(a):
            assert float(b) == pytest.approx(float(a), abs=1e-10)
        else:
            assert not np.isfinite(b)


def test_the_eight_state_rows_sum_to_one():
    rng = np.random.default_rng(1)
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    params = {k: jnp.asarray(v + rng.normal(0, 1)) for k, v in {**STEADY_ENTRY, **BASE, **SHIFTS}.items()}
    matrices = F.transition_matrices(
        params, jnp.asarray(rng.uniform(0, 0.3, (5, N_INTERVALS))), avail, era
    )
    assert np.allclose(np.asarray(matrices).sum(axis=-1), 1.0)
    assert (np.asarray(matrices) >= 0).all()


def _simulate(n, rng):
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    ages = rng.integers(12, 80, size=n)[:, None] + np.arange(N_INTERVALS)[None, :]
    mortality = np.clip(0.0004 * np.exp(0.08 * ages), 0.0, 0.6)
    u = rng.standard_normal(n)[:, None]
    params = {k: jnp.asarray(v) for k, v in {**STEADY_ENTRY, **BASE, **SHIFTS}.items()}
    for name in ("out_tier1", "out_tier1_post", "out_tier2"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS["out"])
    for name in ("ret", "to_tier2", "switch_up", "switch_down"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS[name])
    matrices = np.asarray(F.transition_matrices(params, jnp.asarray(mortality), avail, era))
    initial = np.asarray(F.extend_initial(jnp.asarray(INITIAL)))
    states = np.zeros((n, len(YEARS)), dtype=int)
    states[:, 0] = (rng.random(n)[:, None] > np.cumsum(initial)).sum(axis=1)
    for t in range(1, len(YEARS)):
        rows = matrices[np.arange(n), t - 1, states[:, t - 1]]
        states[:, t] = np.minimum(
            (rng.random(n)[:, None] > np.cumsum(rows, axis=1)).sum(axis=1),
            N_STATES_EXTENDED - 1,
        )
    history = _code(states)
    seen = history.max(axis=1) > 0
    return history[seen], mortality[seen], states[seen]


@pytest.fixture(scope="module")
def churn():
    history, mortality, states = _simulate(50_000, np.random.default_rng(11))
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    five_start = {k: v for k, v in TRUTH.items() if k not in SHIFTS}
    return {
        "history": history,
        "states": states,
        "eight": F.fit(history, mortality, avail, era, avidity=1, quadrature_nodes=15,
                       experience=True, start=TRUTH),
        "five": F.fit(history, mortality, avail, era, avidity=1, quadrature_nodes=15,
                      start=five_start),
    }


def test_first_season_and_time_out_effects_are_recovered(churn):
    fit = churn["eight"]
    assert fit["converged"], fit["message"]
    for name, truth in SHIFTS.items():
        estimate, se = fit["estimates"][name], fit["std_errors"][name]
        assert abs(estimate - truth) < max(3 * se, 0.1), (name, estimate, truth, se)
    contrast = TRUTH["out_tier2"] - TRUTH["out_tier1_post"]
    assert abs(fit["tier_contrast"] - contrast) < 3 * fit["tier_contrast_se"]


def test_the_five_state_model_cannot_absorb_them(churn):
    """Three parameters buy far more than three units of log-likelihood: the
    five-state model, avidity and all, is missing structure, not noise."""
    gain = churn["eight"]["log_likelihood"] - churn["five"]["log_likelihood"]
    assert gain > 100, gain


# --------------------------------------------------------------------------
# Growth and projection on the eight-state model
# --------------------------------------------------------------------------

from pradel_jax.models import multistate_growth as G  # noqa: E402
from pradel_jax.models import multistate_projection as P  # noqa: E402


def _worst_one_step_z(estimates, history, mortality, cohort):
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    prepared = G.prepare(history, mortality)
    result = G.summaries(estimates, prepared, avail, era, avidity=1, nodes=(15,))
    stock = prepared["observations"][:, 0] > 0
    subset = {"all": None, "later": ~stock}[cohort]
    worst = 0.0
    for row in G.census_table(prepared, result, YEARS, subset=subset)[1:]:
        for key in [k for k in row if k.startswith("next_") and k.endswith("_expected")]:
            cell = key[: -len("_expected")]
            if row[f"{cell}_sd"] > 5:
                worst = max(worst, abs(row[cell] - row[key]) / row[f"{cell}_sd"])
    return result, worst


@pytest.fixture(scope="module")
def checked(churn):
    history, mortality, _ = _simulate(50_000, np.random.default_rng(11))
    out = {}
    for model in ("eight", "five"):
        for cohort in ("all", "later"):
            out[model, cohort] = _worst_one_step_z(
                churn[model]["estimates"], history, mortality, cohort
            )
    return out


def test_the_rebuilt_eight_state_model_is_the_fitted_one(churn, checked):
    result, _ = checked["eight", "all"]
    assert result["log_likelihood"] == pytest.approx(churn["eight"]["log_likelihood"], rel=1e-10)


@pytest.mark.parametrize("cohort", ["all", "later"])
def test_the_one_step_check_tells_the_models_apart(checked, cohort):
    """On data with first-season churn and time-out effects, the check passes
    the eight-state fit and fails the five-state one -- the pattern seen on the
    NE and SD data, so the check can tell whether the extension was enough."""
    # One bar for both: within 4 binomial SDs everywhere passes.
    assert checked["eight", cohort][1] < 4, checked["eight", cohort][1]
    assert checked["five", cohort][1] > 4, checked["five", cohort][1]


def test_eight_state_seasons_are_its_fundamental_matrix():
    qx = np.full(101, 0.01)
    params = {**BASE, **SHIFTS}
    seasons = P.seasons_per_recruit(
        P.structural_parameters(params, [], 0), entry_age=0, female=False, qx=qx,
        age_breaks=[], reference_band=0, n_bands=1, horizon_age=1500,
    )
    one = np.ones(1)
    matrix = np.asarray(
        F.transition_matrices(dict(params, entry=0.0), jnp.full((1, 1), 0.01), one, one)
    )[0, 0]
    live = matrix[np.ix_(P.LIVE_EXTENDED, P.LIVE_EXTENDED)]
    p2 = 1.0 / (1.0 + np.exp(-BASE["to_tier2"]))
    start = np.array([0, 0, 0, 1 - p2, p2, 0])
    expected = start @ np.linalg.inv(np.eye(6) - live) @ P.LIVE_EXTENDED_TO
    assert np.allclose(np.asarray(seasons), expected, rtol=1e-8)


def test_with_no_shifts_a_recruit_has_the_five_state_career():
    qx = np.minimum(0.0005 * np.exp(0.085 * np.arange(101)), 0.6)
    kwargs = dict(entry_age=25, female=False, qx=qx, age_breaks=[], reference_band=0, n_bands=1)
    five = P.seasons_per_recruit(P.structural_parameters(BASE, [], 0), **kwargs)
    zero = dict(BASE, out_novice=0.0, cease_novice=0.0, ret_recent=0.0)
    eight = P.seasons_per_recruit(P.structural_parameters(zero, [], 0), **kwargs)
    assert np.allclose(np.asarray(eight), np.asarray(five), rtol=1e-10)
