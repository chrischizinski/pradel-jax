"""What a fitted five-state model implies for a hunter's career.

The fit estimates year-to-year transitions. Growth questions need what those
transitions add up to over a hunter's life: how many seasons a new hunter
spends in Tier I, in Tier II and sitting out before leaving for good.

Why not a growth rate from a projection matrix
----------------------------------------------
Recruits are not produced by existing hunters; they arrive from outside. The
hunter numbers follow ``n[t+1] = U n[t] + b[t+1]``, with U the transitions
among the live states and b the recruits. The leading eigenvalue of U is how
fast an existing group of hunters dwindles (always below 1), not population
growth, and with steady recruitment the numbers settle at
``n* = (I - U)^-1 b``. The rows of ``(I - U)^-1`` -- the fundamental matrix of
an absorbing Markov chain (Caswell, Matrix Population Models, ch. 5) -- are
the expected seasons in each live state per recruit. That is what this module
computes. Equilibrium hunter numbers are then recruits times seasons per
recruit, so the levers (recruitment, sitting out, returning, quitting) can be
compared on one scale.

Age and avidity
---------------
U is not one matrix. Quitting, sitting out and returning differ by age band,
and mortality comes from a life table by age, so a recruit's career is
followed year by year as they age (the hyperstate of age x stage; summing the
occupancy over the years is the fundamental matrix of that larger chain).
Avidity shifts sitting out, returning and tier choice for each hunter, so the
expected seasons are computed at each avidity value and then averaged.
Averaging the transitions first would describe a hunter who does not exist:
the less avid leave first, so the average career is longer than the career of
the average hunter.

Recruits' avidity is the model's standard normal. Entry is not shifted by
avidity and a recruit is seen on entering, so being in the data selects
nobody among recruits; the selection the fit conditions on acts only on
hunters already lapsed when the study began.
"""

from typing import Dict, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .multistate import (
    STATE_OUT,
    STATE_OUT_LONG,
    STATE_TIER1,
    STATE_TIER1_NEW,
    STATE_TIER2,
    STATE_TIER2_NEW,
)
from .multistate_fit import (
    AGE_PROCESSES,
    CLASS_PROCESSES,
    TIER_PROCESSES,
    transition_matrices,
)

LIVE = (STATE_TIER1, STATE_TIER2, STATE_OUT)
LIVE_NAMES = ("tier1", "tier2", "out")
# The eight-state model's live states, and which of LIVE_NAMES each adds to:
# a first season counts toward its tier, both spells out toward "out".
LIVE_EXTENDED = (
    STATE_TIER1, STATE_TIER2, STATE_OUT, STATE_TIER1_NEW, STATE_TIER2_NEW, STATE_OUT_LONG,
)
LIVE_EXTENDED_TO = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float
)


def avidity_grid(dimensions: int, nodes: Sequence[int]):
    """Standard-normal Gauss-Hermite product grid: (M, dimensions) nodes and
    (M,) weights summing to one. No dimensions -> one node at zero."""
    if dimensions == 0:
        return np.zeros((1, 0)), np.ones(1)
    rules = [np.polynomial.hermite_e.hermegauss(int(q)) for q in nodes]
    grid = np.array(np.meshgrid(*[n for n, _ in rules], indexing="ij"))
    grid = grid.reshape(dimensions, -1).T
    weights = np.prod(
        np.array(np.meshgrid(*[w for _, w in rules], indexing="ij")).reshape(
            dimensions, -1
        ),
        axis=0,
    )
    return grid, weights / weights.sum()


def structural_parameters(
    estimates: Mapping[str, float], band_labels: Sequence[str], reference_band: int
) -> Dict:
    """A fit's named estimates -> the ``params`` dict :func:`transition_matrices`
    takes, with each ``<process>_age_<band>`` gathered into a vector over the
    non-reference bands. A band the fit dropped or never had is 0: the
    reference band's value."""
    params = {k: v for k, v in estimates.items() if "_age_" not in k}
    others = [b for i, b in enumerate(band_labels) if i != reference_band]
    for process in AGE_PROCESSES:
        if process == "initial":
            continue
        if any(k.startswith(f"{process}_age_") for k in estimates):
            params[f"{process}_age"] = jnp.array(
                [estimates.get(f"{process}_age_{b}", 0.0) for b in others]
            )
    return params


def avidity_loadings(estimates: Mapping[str, float], dimensions: int) -> jnp.ndarray:
    """(len(CLASS_PROCESSES), dimensions) loadings, laid out as in the fit.
    Built with jnp so the estimates can be traced (one compile for many
    bootstrap draws)."""
    columns = [[estimates[f"avidity_{p}"] for p in CLASS_PROCESSES]]
    if dimensions == 2:
        columns.append(
            [
                estimates[f"avidity2_{p}"] if p in TIER_PROCESSES else 0.0
                for p in CLASS_PROCESSES
            ]
        )
    return jnp.stack(
        [jnp.stack([jnp.asarray(x, dtype=jnp.float64) for x in c]) for c in columns],
        axis=1,
    )


def seasons_per_recruit(
    params: Dict,
    entry_age: int,
    female: bool,
    qx: np.ndarray,
    age_breaks: Sequence[int],
    reference_band: int,
    n_bands: int,
    shift: Optional[jnp.ndarray] = None,
    horizon_age: int = 110,
    year_interval: Optional[int] = None,
) -> jnp.ndarray:
    """Expected seasons in Tier I, Tier II and sitting out for one recruit.

    The recruit enters at ``entry_age`` in the Tier II era, at Tier II with the
    probability ``to_tier2`` -- the entry season counts as a season -- and is
    followed one season at a time until ``horizon_age``, ageing as they go.

    Args:
        params: from :func:`structural_parameters`.
        qx: annual probability of death by single year of age 0..100 for the
            recruit's sex; ages above 100 use the value at 100 (the runner
            already put the 99-100 value there).
        age_breaks: lower edges of the age bands after the first, as in the
            runner (``findInterval``): band = number of breaks <= age.
        shift: (len(CLASS_PROCESSES),) avidity shift on the logits, or None.
        horizon_age: where the career is cut off. By 110 survival is
            negligible.
        year_interval: with calendar-year effects (on returning, on sitting
            out), whose year's rates the whole career uses: an interval index,
            default the last (current conditions). A projection has no
            calendar of its own, so this is a choice, stated with the result.

    Returns:
        (3,) expected seasons: tier1, tier2, out.
    """
    ages = np.arange(entry_age, horizon_age)
    n_steps = len(ages) - 1
    qx = np.asarray(qx, dtype=np.float64)
    mortality = jnp.asarray(qx[np.minimum(ages[:-1], len(qx) - 1)])[None, :]
    band = np.searchsorted(np.asarray(age_breaks), ages[:-1], side="right")
    one_hot = np.delete(np.eye(n_bands)[band], reference_band, axis=-1)[None]

    # Entry moves only NEW, which a recruit has already left; a constant
    # placeholder stands in for the fit's per-year rates, which would not
    # cover these years anyway.
    shifted = {
        k: v
        for k, v in params.items()
        if not k.startswith(("entry_", "ret_year_", "out_year_"))
    }
    shifted["entry"] = 0.0
    years = sorted(
        int(k.split("_")[-1]) for k in params if k.startswith(("ret_year_", "out_year_"))
    )
    if years:
        chosen = years[-1] if year_interval is None else year_interval
        if f"ret_year_{chosen}" in params:
            shifted["ret"] = params["ret"] + params[f"ret_year_{chosen}"]
        if f"out_year_{chosen}" in params:
            for name in ("out_tier1", "out_tier1_post", "out_tier2"):
                shifted[name] = params[name] + params[f"out_year_{chosen}"]
    if shift is not None:
        # On top of the year's shift, not in place of it: add to ``shifted``.
        named = dict(zip(CLASS_PROCESSES, shift))
        for name in ("out_tier1", "out_tier1_post", "out_tier2"):
            shifted[name] = shifted[name] + named["out"]
        for name in ("ret", "to_tier2", "switch_up", "switch_down"):
            shifted[name] = shifted[name] + named[name]
    ones = np.ones(n_steps)
    # A recruit's second and third seasons are steps 1 and 2 after entry.
    tenure = None
    if "out_tenure_2" in params:
        step = np.arange(n_steps)
        tenure = jnp.asarray(
            np.stack([step == 1, step == 2], axis=-1).astype(np.float64)[None]
        )
    matrices = transition_matrices(
        shifted,
        mortality,
        ones,
        ones,
        tenure=tenure,
        band=jnp.asarray(one_hot),
        female=(
            jnp.full((1, n_steps), 1.0 if female else 0.0)
            if "cease_female" in params
            else None
        ),
    )[0]
    extended = "out_novice" in params
    states = jnp.array(LIVE_EXTENDED if extended else LIVE)
    live = matrices[:, states][:, :, states]

    # Recruits enter at Tier II with to_tier2, in a first season if the model
    # has one.
    p2 = jax.nn.sigmoid(shifted["to_tier2"])
    if extended:
        start = jnp.array([0.0, 0.0, 0.0, 1.0 - p2, p2, 0.0])
    else:
        start = jnp.array([1.0 - p2, p2, 0.0])

    def step(occupancy, transition):
        following = occupancy @ transition
        return following, following

    _, path = jax.lax.scan(step, start, live)
    seasons = start + path.sum(axis=0)
    return seasons @ jnp.asarray(LIVE_EXTENDED_TO) if extended else seasons


def expected_seasons(
    estimates: Mapping[str, float],
    entry_age: int,
    female: bool,
    qx: np.ndarray,
    age_breaks: Sequence[int],
    band_labels: Sequence[str],
    reference_band: int,
    avidity: int = 0,
    nodes: Sequence[int] = (41, 15),
    horizon_age: int = 110,
) -> jnp.ndarray:
    """:func:`seasons_per_recruit` averaged over avidity.

    The grid here integrates an outcome, not a likelihood, and is independent
    of the one the fit used; check it has converged by doubling ``nodes``.
    """
    params = structural_parameters(estimates, band_labels, reference_band)
    grid, weights = avidity_grid(avidity, list(nodes)[:avidity])
    if avidity:
        shifts = jnp.asarray(grid) @ avidity_loadings(estimates, avidity).T
    else:
        shifts = jnp.zeros((1, len(CLASS_PROCESSES)))
    per_node = jax.vmap(
        lambda s: seasons_per_recruit(
            params,
            entry_age,
            female,
            qx,
            age_breaks,
            reference_band,
            len(band_labels),
            shift=s,
            horizon_age=horizon_age,
        )
    )(shifts)
    return jnp.asarray(weights) @ per_node
