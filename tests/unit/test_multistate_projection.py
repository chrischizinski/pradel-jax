"""Seasons per recruit: the quantity growth questions are answered with.

Two things have to hold for it to be the number the theory says it is. With
constant rates, following a recruit year by year must give the fundamental
matrix of the absorbing chain. With ageing and avidity, it must give what
simulated careers average to -- which fails if age is applied in the wrong
year or the transitions are averaged over avidity instead of the outcomes.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from pradel_jax.models import multistate_fit as F
from pradel_jax.models import multistate_projection as P
from pradel_jax.models.multistate import STATE_GONE

BASE = {
    "out_tier1": -1.2,
    "out_tier1_post": -1.0,
    "out_tier2": -0.7,
    "ret": -0.9,
    "cease": -2.5,
    "to_tier2": -1.5,
    "switch_up": -2.0,
    "switch_down": 0.3,
}
BREAKS = [16, 25, 35, 45, 55, 65, 75]
LABELS = ["<16", "16-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+", "unknown"]
REFERENCE = 3


def test_constant_rates_give_the_fundamental_matrix():
    """Summing a recruit's occupancy over the years is (I - U)^-1, the
    expected time in each live state of an absorbing Markov chain."""
    qx = np.full(101, 0.01)
    seasons = P.seasons_per_recruit(
        P.structural_parameters(BASE, LABELS, REFERENCE),
        entry_age=0,
        female=False,
        qx=qx,
        age_breaks=BREAKS,
        reference_band=REFERENCE,
        n_bands=len(LABELS),
        horizon_age=1500,
    )
    one = np.ones(1)
    params = dict(BASE, entry=0.0)
    matrix = np.asarray(
        F.transition_matrices(params, jnp.full((1, 1), 0.01), one, one)
    )[0, 0]
    live = matrix[np.ix_(P.LIVE, P.LIVE)]
    p2 = 1.0 / (1.0 + np.exp(-BASE["to_tier2"]))
    start = np.array([1.0 - p2, p2, 0.0])
    expected = start @ np.linalg.inv(np.eye(3) - live)
    assert np.allclose(np.asarray(seasons), expected, rtol=1e-8)


AGED = dict(
    BASE,
    cease_female=0.7,
    avidity_out=-1.5,
    avidity_ret=1.2,
    avidity_to_tier2=0.8,
    avidity_switch_up=0.6,
    avidity_switch_down=-0.6,
    **{f"cease_age_{b}": v for b, v in zip(["<16", "16-24", "65-74", "75+"], [0.8, 0.5, 0.6, 1.2])},
    **{f"out_age_{b}": v for b, v in zip(["<16", "16-24", "75+"], [0.6, 0.4, 0.5])},
    **{f"ret_age_{b}": v for b, v in zip(["<16", "55-64"], [-0.5, 0.3])},
)


def _simulated_careers(n, entry_age, female, qx, rng, horizon_age=110):
    """Careers drawn one hunter-year at a time, with the band and mortality
    looked up separately from the code under test."""
    u = rng.standard_normal(n)
    ages = np.arange(entry_age, horizon_age - 1)
    band = np.array([sum(a >= b for b in BREAKS) for a in ages])
    one_hot = np.delete(np.eye(len(LABELS))[band], REFERENCE, axis=-1)
    params = P.structural_parameters(AGED, LABELS, REFERENCE)
    params["entry"] = 0.0
    loadings = np.asarray(P.avidity_loadings(AGED, 1))[:, 0]
    shift = dict(zip(F.CLASS_PROCESSES, np.outer(loadings, u)))
    for name in ("out_tier1", "out_tier1_post", "out_tier2"):
        params[name] = params[name] + jnp.asarray(shift["out"])[:, None]
    for name in ("ret", "to_tier2", "switch_up", "switch_down"):
        params[name] = params[name] + jnp.asarray(shift[name])[:, None]
    steps = len(ages)
    ones = np.ones(steps)
    matrices = np.asarray(
        F.transition_matrices(
            params,
            jnp.asarray(np.broadcast_to(qx[np.minimum(ages, 100)], (n, steps))),
            ones,
            ones,
            band=jnp.asarray(np.broadcast_to(one_hot, (n, steps, len(LABELS) - 1))),
            female=jnp.full((n, steps), 1.0 if female else 0.0),
        )
    )
    p2 = 1.0 / (1.0 + np.exp(-(AGED["to_tier2"] + shift["to_tier2"])))
    state = np.where(rng.random(n) < p2, 2, 1)
    counts = np.zeros((n, 3))
    column = {1: 0, 2: 1, 3: 2}
    for t in range(steps + 1):
        for s, c in column.items():
            counts[:, c] += state == s
        if t == steps:
            break
        rows = matrices[np.arange(n), t, state]
        cumulative = rows.cumsum(axis=1)
        state = (rng.random(n)[:, None] > cumulative).sum(axis=1)
        state = np.minimum(state, STATE_GONE)
    return counts


@pytest.mark.parametrize("entry_age,female", [(14, False), (40, True)])
def test_ageing_and_avidity_match_simulated_careers(entry_age, female):
    rng = np.random.default_rng(entry_age)
    qx = np.minimum(0.0005 * np.exp(0.085 * np.arange(101)), 0.6)
    careers = _simulated_careers(60_000, entry_age, female, qx, rng)
    expected = np.asarray(
        P.expected_seasons(
            AGED, entry_age, female, qx, BREAKS, LABELS, REFERENCE, avidity=1
        )
    )
    standard_error = careers.std(axis=0) / np.sqrt(len(careers))
    assert np.all(np.abs(careers.mean(axis=0) - expected) < 4 * standard_error), (
        careers.mean(axis=0),
        expected,
        standard_error,
    )


def test_the_average_hunter_is_not_the_average_career():
    """Active seasons at average avidity differ from active seasons averaged
    over avidity, so averaging the transitions instead of the outcomes would
    be caught.

    The whole career, active plus sitting out, does not move: avidity loads on
    sitting out, returning and tier choice but not on quitting, so in this
    model an avid hunter splits the same career differently rather than
    staying longer."""
    qx = np.minimum(0.0005 * np.exp(0.085 * np.arange(101)), 0.6)
    averaged = np.asarray(
        P.expected_seasons(AGED, 30, False, qx, BREAKS, LABELS, REFERENCE, avidity=1)
    )
    typical = np.asarray(
        P.expected_seasons(AGED, 30, False, qx, BREAKS, LABELS, REFERENCE, avidity=0)
    )
    active_averaged, active_typical = averaged[:2].sum(), typical[:2].sum()
    assert abs(active_averaged - active_typical) > 0.01 * active_typical
    assert averaged.sum() == pytest.approx(typical.sum(), rel=1e-9)


def test_the_outcome_grid_has_converged():
    qx = np.minimum(0.0005 * np.exp(0.085 * np.arange(101)), 0.6)
    coarse, fine = (
        np.asarray(
            P.expected_seasons(
                AGED, 30, False, qx, BREAKS, LABELS, REFERENCE, avidity=1, nodes=(q,)
            )
        )
        for q in (41, 81)
    )
    assert np.allclose(coarse, fine, rtol=1e-6)


def test_avidity_does_not_drop_the_calendar_year_shift():
    """A year's rates apply at every avidity. The avidity shift once
    overwrote the year's shift instead of adding to it, so a projection under
    2024-25 conditions silently used the reference year's: 7.7 active seasons
    per Nebraska recruit where the fit implied 5.4."""
    estimates = dict(BASE, ret_year_8=-0.7, out_year_8=0.2)
    settings = dict(
        entry_age=30, female=False, qx=np.full(101, 0.01), age_breaks=BREAKS,
        reference_band=REFERENCE, n_bands=len(LABELS), year_interval=8,
    )
    params = P.structural_parameters(estimates, LABELS, REFERENCE)
    zero = jnp.zeros(len(F.CLASS_PROCESSES))
    assert np.allclose(
        np.asarray(P.seasons_per_recruit(params, shift=zero, **settings)),
        np.asarray(P.seasons_per_recruit(params, **settings)),
    )
