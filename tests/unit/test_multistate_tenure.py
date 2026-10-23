"""Experience past the first season, and calendar effects on returning.

The eight-state fit to the NE and SD data still over-predicted recruits'
staying by 15-30% in their second and third seasons, and returns drifted by
calendar year. These tests check the tenure indicators against hand-worked
histories, that zero shifts give the eight-state model, that the shifts are
recovered when tenure follows each simulated hunter's own first record, and
that the growth and projection code use them as the fit does.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from pradel_jax.models import multistate_fit as F
from pradel_jax.models import multistate_growth as G
from pradel_jax.models import multistate_projection as P
from pradel_jax.models.multistate import (
    N_STATES_EXTENDED,
    OBS_NONE,
    OBS_TIER1,
    OBS_TIER2,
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
    "cease": -2.6,
    "to_tier2": -1.6,
    "switch_up": -2.2,
    "switch_down": -0.5,
    "out_novice": 0.3,
    "cease_novice": 1.8,
    "ret_recent": 0.6,
}
STEADY_ENTRY = {
    f"entry_{t}": float(np.log(1 / (N_INTERVALS - t)) - np.log1p(-1 / (N_INTERVALS - t)))
    for t in range(N_INTERVALS - 1)
}
TENURE_TRUTH = {"out_tenure_2": 0.7, "out_tenure_3": 0.35, "cease_tenure_2": 0.9, "cease_tenure_3": 0.4}
RET_YEAR_TRUTH = {f"ret_year_{t}": -0.08 * (t - 1) for t in range(F.RET_YEAR_FROM, N_INTERVALS)}
# A dip in one season and a rebound, as NE 2023-2024.
OUT_YEAR_TRUTH = {f"out_year_{t}": 0.0 for t in [1, 2, 3, 4, 6, 7, 8]}
OUT_YEAR_TRUTH.update(out_year_6=0.5, out_year_7=-0.3)
LOADINGS = {"out": -1.2, "ret": 1.0, "to_tier2": 0.6, "switch_up": 0.4, "switch_down": -0.4}
INITIAL = np.array([0.35, 0.5, 0.0, 0.15, 0.0])
TRUTH = {
    **STEADY_ENTRY,
    **BASE,
    **TENURE_TRUTH,
    **RET_YEAR_TRUTH,
    **OUT_YEAR_TRUTH,
    "initial_new": float(np.log(0.35 / 0.5)),
    "initial_out": float(np.log(0.15 / 0.5)),
    **{f"avidity_{k}": v for k, v in LOADINGS.items()},
}


def test_tenure_is_read_from_the_first_record():
    history = np.array(
        [
            [1, 1, 1, 1, 1],  # first season: settled throughout
            [0, 1, 1, 0, 1],  # first record 2nd occasion
            [0, 0, 0, 2, 2],  # first record 4th occasion
            [0, 0, 0, 0, 1],  # first record last occasion: no interval after it
        ]
    )
    tenure = F.tenure_indicators(history)
    assert tenure.shape == (4, 4, 2)
    assert not tenure[0].any()
    # first record at occasion 1: interval 2 is its 2nd season, 3 its 3rd
    assert tenure[1, :, 0].tolist() == [0, 0, 1, 0]
    assert tenure[1, :, 1].tolist() == [0, 0, 0, 1]
    assert not tenure[2].any() and not tenure[3].any()
    # 2nd and 3rd seasons whether or not the hunter registered in them
    assert tenure[1, 2, 0] == 1 and history[1, 3] == 0


def test_sitting_out_shifts_skip_the_first_interval_of_each_era():
    """Tier II begins 2021: intervals 0-4 start before it, 5-8 after. The
    first of each era is the reference, as out_tier1 / out_tier1_post already
    give each era its own level."""
    _, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    assert F.out_year_intervals(era) == [1, 2, 3, 4, 6, 7, 8]
    assert sorted(int(k.split("_")[-1]) for k in OUT_YEAR_TRUTH) == [1, 2, 3, 4, 6, 7, 8]


def test_with_no_shifts_it_is_the_eight_state_model():
    rng = np.random.default_rng(0)
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    params = {k: jnp.asarray(v) for k, v in {**STEADY_ENTRY, **BASE}.items()}
    zero = dict(
        params,
        **{k: 0.0 for k in {**TENURE_TRUTH, **RET_YEAR_TRUTH, **OUT_YEAR_TRUTH}},
    )
    pi = F.extend_initial(jnp.asarray(INITIAL))
    for _ in range(200):
        history = rng.integers(0, 3, size=(1, len(YEARS))).astype(np.int32)
        if history.max() == 0:
            continue
        mortality = jnp.full((1, N_INTERVALS), 0.01)
        tenure = jnp.asarray(F.tenure_indicators(history))
        a = conditional_log_likelihood(
            jnp.asarray(history[0]), F.transition_matrices(params, mortality, avail, era)[0], pi
        )
        b = conditional_log_likelihood(
            jnp.asarray(history[0]),
            F.transition_matrices(zero, mortality, avail, era, tenure=tenure)[0],
            pi,
        )
        if np.isfinite(a):
            assert float(b) == pytest.approx(float(a), abs=1e-10)


def _simulate(n, rng):
    """Tenure depends on each hunter's own first record, so the matrices are
    chosen step by step from the three possible tenure values."""
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    ages = rng.integers(12, 80, size=n)[:, None] + np.arange(N_INTERVALS)[None, :]
    mortality = np.clip(0.0004 * np.exp(0.08 * ages), 0.0, 0.6)
    u = rng.standard_normal(n)[:, None]
    params = {k: jnp.asarray(v) for k, v in TRUTH.items() if not k.startswith(("initial", "avidity"))}
    for name in ("out_tier1", "out_tier1_post", "out_tier2"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS["out"])
    for name in ("ret", "to_tier2", "switch_up", "switch_down"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS[name])
    by_tenure = [
        np.asarray(
            F.transition_matrices(
                params, jnp.asarray(mortality), avail, era,
                tenure=jnp.broadcast_to(jnp.asarray(code, dtype=float), (n, N_INTERVALS, 2)),
            )
        )
        for code in ([0, 0], [1, 0], [0, 1])
    ]
    initial = np.asarray(F.extend_initial(jnp.asarray(INITIAL)))
    states = np.zeros((n, len(YEARS)), dtype=int)
    states[:, 0] = (rng.random(n)[:, None] > np.cumsum(initial)).sum(axis=1)
    observed = np.isin(states[:, 0], [STATE_TIER1, STATE_TIER2, STATE_TIER1_NEW, STATE_TIER2_NEW])
    first = np.where(observed, 0, -1)
    for t in range(1, len(YEARS)):
        since = np.where(first > 0, (t - 1) - first, -1)
        which = np.where(since == 1, 1, np.where(since == 2, 2, 0))
        rows = np.stack([m[np.arange(n), t - 1, states[:, t - 1]] for m in by_tenure])
        rows = rows[which, np.arange(n)]
        states[:, t] = np.minimum(
            (rng.random(n)[:, None] > np.cumsum(rows, axis=1)).sum(axis=1), N_STATES_EXTENDED - 1
        )
        now = np.isin(states[:, t], [STATE_TIER1, STATE_TIER2, STATE_TIER1_NEW, STATE_TIER2_NEW])
        first = np.where((first < 0) & now, t, first)
    tier1 = np.isin(states, [STATE_TIER1, STATE_TIER1_NEW])
    tier2 = np.isin(states, [STATE_TIER2, STATE_TIER2_NEW])
    history = np.where(tier1, OBS_TIER1, np.where(tier2, OBS_TIER2, OBS_NONE)).astype(np.int32)
    seen = history.max(axis=1) > 0
    return history[seen], mortality[seen]


@pytest.fixture(scope="module")
def tenured():
    history, mortality = _simulate(60_000, np.random.default_rng(23))
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    fit = F.fit(history, mortality, avail, era, avidity=1, quadrature_nodes=15,
                experience=True, tenure=True, ret_year=True, out_year=True, start=TRUTH)
    return dict(fit=fit, history=history, mortality=mortality)


def test_tenure_and_year_effects_are_recovered(tenured):
    fit = tenured["fit"]
    assert fit["converged"], fit["message"]
    for name, truth in {**TENURE_TRUTH, **RET_YEAR_TRUTH, **OUT_YEAR_TRUTH}.items():
        estimate, se = fit["estimates"][name], fit["std_errors"][name]
        assert abs(estimate - truth) < max(3 * se, 0.1), (name, estimate, truth, se)


def test_the_growth_code_rebuilds_the_tenure_model(tenured):
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    prepared = G.prepare(tenured["history"], tenured["mortality"])
    result = G.summaries(tenured["fit"]["estimates"], prepared, avail, era, avidity=1, nodes=(15,))
    assert result["log_likelihood"] == pytest.approx(tenured["fit"]["log_likelihood"], rel=1e-10)


def test_a_recruits_career_uses_tenure_and_the_chosen_years_returns():
    """Seasons per recruit, against the same career multiplied out step by
    step with tenure set by hand (2nd season = step 1, 3rd = step 2) and the
    last interval's return and sitting-out rates throughout."""
    params = {k: v for k, v in TRUTH.items() if not k.startswith(("entry_", "initial", "avidity"))}
    qx = np.full(101, 0.01)
    seasons = np.asarray(
        P.seasons_per_recruit(
            P.structural_parameters(params, [], 0), entry_age=20, female=False, qx=qx,
            age_breaks=[], reference_band=0, n_bands=1, horizon_age=200,
        )
    )
    last = N_INTERVALS - 1
    plain = {
        k: v for k, v in params.items()
        if not k.startswith(("ret_year_", "out_year_", "out_tenure", "cease_tenure"))
    }
    plain["ret"] = params["ret"] + params[f"ret_year_{last}"]
    for name in ("out_tier1", "out_tier1_post", "out_tier2"):
        plain[name] = params[name] + params[f"out_year_{last}"]
    plain["entry"] = 0.0
    one = np.ones(1)
    occupancy = np.zeros(N_STATES_EXTENDED)
    p2 = 1 / (1 + np.exp(-params["to_tier2"]))
    occupancy[[STATE_TIER1_NEW, STATE_TIER2_NEW]] = [1 - p2, p2]
    total = occupancy.copy()
    # Ages 20..199: 180 seasons, 179 steps between them, as the projection.
    for step in range(179):
        shifted = dict(plain)
        if step in (1, 2):
            k = "2" if step == 1 else "3"
            shifted["out_tier1"] = plain["out_tier1"] + params[f"out_tenure_{k}"]
            shifted["out_tier1_post"] = plain["out_tier1_post"] + params[f"out_tenure_{k}"]
            shifted["out_tier2"] = plain["out_tier2"] + params[f"out_tenure_{k}"]
            shifted["cease"] = plain["cease"] + params[f"cease_tenure_{k}"]
        matrix = np.asarray(F.transition_matrices(shifted, jnp.full((1, 1), 0.01), one, one))[0, 0]
        occupancy = occupancy @ matrix
        total += occupancy
    expected = total[list(P.LIVE_EXTENDED)] @ P.LIVE_EXTENDED_TO
    assert np.allclose(seasons, expected, rtol=1e-8)


def test_the_truth_is_near_the_maximum(tenured):
    """With 34 free behaviour parameters, the true values should sit within a
    few tens of log-likelihood units of the maximum. A gap of 116 is how the
    seen-probability bug showed itself: tenure, read from a hunter's record,
    had been used for the record-less history that probability is about."""
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    prepared = G.prepare(tenured["history"], tenured["mortality"])
    at_truth = G.summaries(TRUTH, prepared, avail, era, avidity=1, nodes=(15,))
    gap = tenured["fit"]["log_likelihood"] - at_truth["log_likelihood"]
    assert 0 <= gap < 40, gap
