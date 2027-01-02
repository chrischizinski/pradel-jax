"""Posterior states and the expected census, on data with known states.

The growth numbers rest on three things: the components rebuilt from a fit's
estimates are the fit's model (same log-likelihood); the posterior says where
hunters really were (the lapsed pool and the new-versus-lapsed split recover
the simulated truth); and the expected census matches the census when the
model is right, so a mismatch on real data means misfit, not arithmetic.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from pradel_jax.models import multistate_fit as F
from pradel_jax.models import multistate_growth as G
from pradel_jax.models.multistate import (
    N_STATES,
    OBS_NONE,
    OBS_TIER1,
    OBS_TIER2,
    STATE_NEW,
    STATE_OUT,
    STATE_TIER1,
    STATE_TIER2,
)

YEARS = np.arange(2016, 2026)
N_INTERVALS = len(YEARS) - 1
FIRST_TIER2_YEAR = 2021
BEHAVIOUR = {
    "out_tier1": -1.0,
    "out_tier1_post": -0.9,
    "out_tier2": -0.6,
    "ret": -1.1,
    "cease": -2.4,
    "to_tier2": -1.6,
    "switch_up": -2.2,
    "switch_down": -0.5,
}
STEADY_ENTRY = {
    f"entry_{t}": float(np.log(1 / (N_INTERVALS - t)) - np.log1p(-1 / (N_INTERVALS - t)))
    for t in range(N_INTERVALS - 1)
}
LOADINGS = {"out": -1.2, "ret": 1.0, "to_tier2": 0.6, "switch_up": 0.4, "switch_down": -0.4}
INITIAL = {"new": 0.35, "tier1": 0.5, "out": 0.15}
TRUTH = {
    **STEADY_ENTRY,
    **BEHAVIOUR,
    "initial_new": float(np.log(INITIAL["new"] / INITIAL["tier1"])),
    "initial_out": float(np.log(INITIAL["out"] / INITIAL["tier1"])),
    "cease_female": 0.6,
    **{f"avidity_{k}": v for k, v in LOADINGS.items()},
}


def _simulate(n, rng):
    """Histories and the true states behind them, seen hunters only."""
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    ages = rng.integers(12, 80, size=n)[:, None] + np.arange(N_INTERVALS)[None, :]
    female = (rng.random(n) < 0.12).astype(float)
    mortality = np.clip(0.0004 * np.exp(0.08 * ages), 0.0, 0.6)
    u = rng.standard_normal(n)[:, None]
    params = {k: jnp.asarray(v) for k, v in {**STEADY_ENTRY, **BEHAVIOUR}.items()}
    params["cease_female"] = jnp.asarray(TRUTH["cease_female"])
    for name in ("out_tier1", "out_tier1_post", "out_tier2"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS["out"])
    for name in ("ret", "to_tier2", "switch_up", "switch_down"):
        params[name] = params[name] + jnp.asarray(u * LOADINGS[name])
    matrices = np.asarray(
        F.transition_matrices(
            params,
            jnp.asarray(mortality),
            avail,
            era,
            female=jnp.asarray(np.broadcast_to(female[:, None], mortality.shape)),
        )
    )
    initial = np.zeros(N_STATES)
    initial[[STATE_NEW, STATE_TIER1, STATE_OUT]] = [INITIAL[k] for k in ("new", "tier1", "out")]
    states = np.zeros((n, len(YEARS)), dtype=int)
    states[:, 0] = (rng.random(n)[:, None] > np.cumsum(initial)).sum(axis=1)
    for t in range(1, len(YEARS)):
        rows = matrices[np.arange(n), t - 1, states[:, t - 1]]
        states[:, t] = (rng.random(n)[:, None] > np.cumsum(rows, axis=1)).sum(axis=1)
    history = np.where(
        states == STATE_TIER1, OBS_TIER1, np.where(states == STATE_TIER2, OBS_TIER2, OBS_NONE)
    ).astype(np.int32)
    seen = history.max(axis=1) > 0
    return history[seen], mortality[seen], female[seen], states[seen]


@pytest.fixture(scope="module")
def world():
    history, mortality, female, states = _simulate(40_000, np.random.default_rng(7))
    avail, era = F.regime_indicators(YEARS, FIRST_TIER2_YEAR)
    fit = F.fit(
        history, mortality, avail, era, female=female, avidity=1,
        quadrature_nodes=15, start=TRUTH,
    )
    prepared = G.prepare(history, mortality, female=female)
    result = G.summaries(
        fit["estimates"], prepared, avail, era, avidity=1, nodes=(15,)
    )
    # Ungrouped too, so true states line up with posteriors hunter by hunter.
    single = {
        "observations": history,
        "mortality": mortality,
        "band": None,
        "female": np.broadcast_to(female[:, None], mortality.shape),
        "counts": np.ones(len(history)),
    }
    return dict(
        fit=fit, prepared=prepared, result=result, history=history, states=states,
        single=single,
        single_result=G.summaries(fit["estimates"], single, avail, era, avidity=1, nodes=(15,)),
        truth_result=G.summaries(TRUTH, single, avail, era, avidity=1, nodes=(15,)),
    )


def test_the_rebuilt_model_is_the_fitted_model(world):
    assert world["fit"]["converged"], world["fit"]["message"]
    assert world["result"]["log_likelihood"] == pytest.approx(
        world["fit"]["log_likelihood"], rel=1e-10
    )


def test_a_season_between_two_records_is_sitting_out(world):
    """Seen before and after, not seen in between: not new, not gone."""
    obs, post = world["history"], world["single_result"]["posterior"]
    gap = (obs[:, :-2] > 0) & (obs[:, 1:-1] == 0) & (obs[:, 2:] > 0)
    rows, cols = np.nonzero(gap)
    assert len(rows) > 1000
    assert np.allclose(post[rows, cols + 1, STATE_OUT], 1.0, atol=1e-10)


def _within_noise(probabilities, truth):
    """Posterior probabilities summed against the true count, allowing for
    the per-hunter coin flips: 4 binomial SDs."""
    sd = np.sqrt(np.sum(probabilities * (1 - probabilities)))
    return abs(probabilities.sum() - truth) < 4 * sd, (probabilities.sum(), truth, sd)


def test_the_posterior_is_calibrated_at_the_true_parameters(world):
    """Summed over hunters, P(sitting out) and P(new before first record)
    must match how many really were, in every season -- including the early
    ones, so the machinery itself is right; what makes those unreportable is
    parameter uncertainty, tested below."""
    obs, states = world["history"], world["states"]
    post = world["truth_result"]["posterior"]
    active = obs > 0
    for t in range(1, len(YEARS)):
        first = active[:, t] & ~active[:, :t].any(axis=1)
        ok, detail = _within_noise(
            first * post[:, t - 1, STATE_NEW], np.sum(first & (states[:, t - 1] == STATE_NEW))
        )
        assert ok, (YEARS[t], "new", detail)
        window = active[:, max(0, t - 4) : t].any(axis=1) & ~active[:, t]
        ok, detail = _within_noise(
            window * post[:, t, STATE_OUT], np.sum(window & (states[:, t] == STATE_OUT))
        )
        assert ok, (YEARS[t], "lapsed", detail)


def test_the_fitted_lapsed_pool_is_close_to_the_truth(world):
    obs, states = world["history"], world["states"]
    rows = G.census_table(world["single"], world["single_result"], YEARS)
    active = obs > 0
    for t, row in enumerate(rows[4:], start=4):
        window = active[:, t - 4 : t].any(axis=1)
        truth = np.sum(window & (states[:, t] == STATE_OUT))
        assert row["recently_lapsed"] == pytest.approx(truth, rel=0.03), (YEARS[t], truth)
        assert row["first_seen_new"] + row["first_seen_lapsed_before"] == pytest.approx(
            row["first_seen"], rel=1e-9
        )


def test_the_early_split_is_withheld_because_it_rests_on_the_initial_weights(world):
    """In 2017 the new-versus-lapsed split moves by several percent between
    the true and the fitted initial weights, though the fit is within one SE
    of the truth: the reason it is not reported before the lapsed pool is."""
    at_truth = world["truth_result"]
    first = (world["history"][:, 1] > 0) & (world["history"][:, 0] == 0)
    fitted = first @ world["single_result"]["posterior"][:, 0, STATE_NEW]
    true_weights = first @ at_truth["posterior"][:, 0, STATE_NEW]
    assert abs(fitted - true_weights) > 0.04 * true_weights
    rows = G.census_table(world["single"], world["single_result"], YEARS)
    assert all(np.isnan(r["first_seen_new"]) for r in rows[1:4])


def test_the_expected_census_matches_the_census_when_the_model_is_right(world):
    """Within 4 binomial SDs at the fitted parameters, every season, every
    tier and every season-to-season move between tiers."""
    rows = G.census_table(world["prepared"], world["result"], YEARS)
    checked = 0
    for row in rows:
        cells = ["tier1", "tier2"] + [
            k[: -len("_expected")] for k in row if "_to_" in k and k.endswith("_expected")
        ]
        for cell in cells:
            if row[f"{cell}_sd"] > 0:
                checked += 1
                z = (row[cell] - row[f"{cell}_expected"]) / row[f"{cell}_sd"]
                assert abs(z) < 4, (row["season"], cell, row[cell], row[f"{cell}_expected"])
    assert checked > 30


@pytest.mark.parametrize("cohort", ["all", "first_season", "later"])
def test_one_step_predictions_are_calibrated_within_cohorts(world, cohort):
    """Predicting each season from each hunter's own past conditions on that
    past, so splitting hunters by it (here: active in the first season or
    not) must still match. That is what lets the check locate misfit on real
    data, where the unconditional census cannot be split this way."""
    prepared = world["prepared"]
    stock = prepared["observations"][:, 0] > 0
    subset = {"all": None, "first_season": stock, "later": ~stock}[cohort]
    rows = G.census_table(prepared, world["result"], YEARS, subset=subset)
    checked = 0
    for row in rows[1:]:
        for key in [k for k in row if k.startswith("next_") and k.endswith("_expected")]:
            cell = key[: -len("_expected")]
            if row[f"{cell}_sd"] > 5:
                checked += 1
                z = (row[cell] - row[key]) / row[f"{cell}_sd"]
                assert abs(z) < 4, (row["season"], cell, row[cell], row[key])
    assert checked > 20


def test_the_grouped_and_ungrouped_tables_agree(world):
    grouped = G.census_table(world["prepared"], world["result"], YEARS)
    single = G.census_table(world["single"], world["single_result"], YEARS)
    for a, b in zip(grouped, single):
        for key in a:
            if not np.isnan(a[key]):
                assert a[key] == pytest.approx(b[key], rel=1e-9), key
