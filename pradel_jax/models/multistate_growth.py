"""Where each hunter probably was, under a fitted five-state model.

Registration is a census of active hunters, so the active counts need no
model. What does: whether a hunter not registered in a season was sitting out
or gone for good, and whether a first-time registrant was new or had lapsed
before the records begin. Both come from each hunter's posterior state
probabilities, ``P(state at t | their whole history)``, from the standard
forward-backward recursion run at every avidity value and weighted by how
well each value explains the history.

The same pieces give the check the growth numbers depend on: the model's
expected number of active hunters by tier and season, and of hunters staying
or switching between seasons, against the census.

The components are rebuilt here from a fit's named estimates;
:func:`summaries` returns the log-likelihood they imply, which must equal the
fit's, so any drift from :func:`pradel_jax.models.multistate_fit.fit` shows.
"""

from typing import Dict, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .multistate import (
    N_STATES,
    STATE_NEW,
    STATE_OUT,
    STATE_OUT_LONG,
    STATE_TIER1,
    STATE_TIER1_NEW,
    STATE_TIER2,
    STATE_TIER2_NEW,
    emission_for,
)
from .multistate_fit import (
    CLASS_PROCESSES,
    extend_initial,
    group_records,
    initial_distribution,
    tenure_indicators,
    transition_matrices,
)
from .multistate_projection import avidity_grid, avidity_loadings, structural_parameters



def state_sets(n_states: int) -> Dict:
    """Which states make up Tier I, Tier II and sitting out: in the
    eight-state model a first season counts toward its tier and both spells
    out count as out."""
    if n_states == N_STATES:
        return {"tier1": [STATE_TIER1], "tier2": [STATE_TIER2], "out": [STATE_OUT]}
    return {
        "tier1": [STATE_TIER1, STATE_TIER1_NEW],
        "tier2": [STATE_TIER2, STATE_TIER2_NEW],
        "out": [STATE_OUT, STATE_OUT_LONG],
    }


def prepare(
    observations: np.ndarray,
    mortality: np.ndarray,
    age_bands: Optional[np.ndarray] = None,
    n_bands: int = 0,
    reference_band: Optional[int] = None,
    female: Optional[np.ndarray] = None,
) -> Dict:
    """Group identical hunters exactly as :func:`fit` does (same inputs)."""
    extras = [np.asarray(mortality, dtype=np.float64)]
    if age_bands is not None:
        extras.append(np.asarray(age_bands, dtype=np.float64))
    if female is not None:
        extras.append(
            np.broadcast_to(
                np.asarray(female, dtype=np.float64)[:, None], extras[0].shape
            )
        )
    grouped = group_records(np.asarray(observations), *extras)
    pieces = iter(grouped[1:-1])
    out = {"observations": grouped[0], "mortality": next(pieces), "band": None}
    if age_bands is not None:
        one_hot = np.eye(n_bands)[next(pieces).astype(int)]
        out["band"] = np.delete(one_hot, reference_band, axis=-1)
    out["female"] = next(pieces) if female is not None else None
    out["counts"] = grouped[-1]
    return out


def _initial(estimates, band_labels, reference_band, band):
    """Per-group initial distribution, with the age shifts on the first
    interval's band as in the fit."""
    extended = "out_novice" in estimates
    base = jnp.array([estimates["initial_new"], estimates["initial_out"]])
    if band is None or not any(k.startswith("initial_new_age_") for k in estimates):
        pi = initial_distribution(base)[None]
        return extend_initial(pi) if extended else pi
    others = [b for i, b in enumerate(band_labels) if i != reference_band]
    vectors = jnp.stack(
        [
            jnp.array([estimates.get(f"initial_{w}_age_{b}", 0.0) for b in others])
            for w in ("new", "out")
        ],
        axis=-1,
    )
    shifts = jnp.asarray(band[:, 0, :]) @ vectors
    pi = jax.vmap(lambda s: initial_distribution(base + s))(shifts)
    return extend_initial(pi) if extended else pi


def _forward_backward(obs, matrices, pi):
    """Scaled forward-backward for one history: (log P(history), posterior
    state probabilities (T, N_STATES))."""
    emit = emission_for(pi.shape[-1])[obs]
    a0 = pi * emit[0]
    c0 = a0.sum()
    a0 = a0 / c0

    def forward(alpha, inputs):
        transition, e = inputs
        alpha = (alpha @ transition) * e
        c = alpha.sum()
        alpha = alpha / jnp.where(c > 0, c, 1.0)
        return alpha, (alpha, c)

    _, (alphas, cs) = jax.lax.scan(forward, a0, (matrices, emit[1:]))
    alphas = jnp.concatenate([a0[None], alphas])
    cs = jnp.concatenate([c0[None], cs])

    def backward(beta, inputs):
        transition, e_next, c_next = inputs
        beta = transition @ (e_next * beta) / jnp.where(c_next > 0, c_next, 1.0)
        return beta, beta

    last = jnp.ones(pi.shape[-1])
    _, betas = jax.lax.scan(backward, last, (matrices, emit[1:], cs[1:]), reverse=True)
    betas = jnp.concatenate([betas, last[None]])
    # Also the filtered states P(state_t | records to t) and the running
    # log P(records to t), for one-step-ahead prediction.
    log_cs = jnp.log(cs)
    return jnp.sum(log_cs), alphas * betas, alphas, jnp.cumsum(log_cs)


def _marginals(matrices, pi):
    """Unconditional state distribution at each occasion (T, N_STATES) and
    the joint of consecutive states (T - 1, N_STATES, N_STATES)."""

    def step(p, transition):
        joint = p[:, None] * transition
        return joint.sum(axis=0), (p, joint)

    last, (states, joints) = jax.lax.scan(step, pi, matrices)
    return jnp.concatenate([states, last[None]]), joints


def summaries(
    estimates: Mapping[str, float],
    prepared: Dict,
    tier2_available: np.ndarray,
    comparison_era: np.ndarray,
    band_labels: Sequence[str] = (),
    reference_band: Optional[int] = None,
    avidity: int = 0,
    nodes: Sequence[int] = (31, 7),
) -> Dict:
    """Posterior states and the model's expected census, per group.

    Returns dict of numpy arrays: ``log_likelihood`` (conditioned on being
    seen, as fitted); ``posterior`` (G, T, N_STATES); ``expected_states``
    (G, T, N_STATES), each group's state distribution given only that it is
    seen and its covariates -- its TIER1 and TIER2 columns are the expected
    census; ``expected_pairs`` (G, T - 1, N_STATES, N_STATES) the same for
    consecutive seasons. The ``expected_*`` columns are meaningful only for
    active states: being active implies being seen, while OUT does not.
    ``one_step`` (G, T - 1, N_STATES): the state at t + 1 given the records up
    to t, for hunters already seen by t (for the rest it ignores that they
    are seen later, and is not used). Unlike ``expected_*`` it conditions on
    each hunter's own past, so it can be compared within groups defined by
    that past -- the check that locates misfit.
    """
    if any(k.startswith("class") for k in estimates):
        raise ValueError("latent-class fits are not supported; use avidity")
    if "cease_age" in estimates:
        raise ValueError("a linear age slope on cease is not supported")
    params = structural_parameters(estimates, band_labels, reference_band)
    obs = jnp.asarray(prepared["observations"])
    mortality = jnp.asarray(prepared["mortality"])
    band = None if prepared["band"] is None else jnp.asarray(prepared["band"])
    female = None if prepared["female"] is None else jnp.asarray(prepared["female"])
    tenure = (
        jnp.asarray(tenure_indicators(prepared["observations"]))
        if "out_tenure_2" in estimates
        else None
    )
    pi = _initial(estimates, band_labels, reference_band, prepared["band"])
    n_states = pi.shape[-1]
    pi = jnp.broadcast_to(pi, (obs.shape[0], n_states))

    grid, weights = avidity_grid(avidity, list(nodes)[:avidity])
    if avidity:
        shifts = jnp.asarray(grid) @ avidity_loadings(estimates, avidity).T
    else:
        shifts = jnp.zeros((1, len(CLASS_PROCESSES)))
    log_w = jnp.log(jnp.asarray(weights))

    def matrices_for(shift, record=True):
        named = dict(zip(CLASS_PROCESSES, shift))
        shifted = dict(params)
        for name in ("out_tier1", "out_tier1_post", "out_tier2"):
            shifted[name] = params[name] + named["out"]
        for name in ("ret", "to_tier2", "switch_up", "switch_down"):
            shifted[name] = params[name] + named[name]
        # No record, no tenure: the probability of being seen is about a
        # hunter with no first record (see multistate_fit.fit).
        return transition_matrices(
            shifted, mortality, tier2_available, comparison_era, band=band, female=female,
            tenure=tenure if record else None,
        )

    def first_pass(shift):
        m = matrices_for(shift)
        log_h, _, _, running = jax.vmap(_forward_backward)(obs, m, pi)
        unseen = m if tenure is None else matrices_for(shift, record=False)
        never = jax.vmap(_forward_backward)(jnp.zeros_like(obs), unseen, pi)[0]
        return log_h, jnp.log(-jnp.expm1(jnp.minimum(never, -1e-12))), running

    # (M, G) and (M, G, T)
    log_h, log_seen, running = jax.lax.map(jax.checkpoint(first_pass), shifts)
    mix_h = jax.scipy.special.logsumexp(log_w[:, None] + log_h, axis=0)
    mix_seen = jax.scipy.special.logsumexp(log_w[:, None] + log_seen, axis=0)
    responsibility = jnp.exp(log_w[:, None] + log_h - mix_h)  # P(node | history)
    seen_weight = jnp.exp(log_w[:, None] - mix_seen)  # w_m / P(seen)
    # P(node | records up to t): what a one-step-ahead prediction weights by.
    so_far = log_w[:, None, None] + running
    so_far = jnp.exp(so_far - jax.scipy.special.logsumexp(so_far, axis=0))

    def second_pass(carry, inputs):
        shift, r, v, q = inputs
        m = matrices_for(shift)
        _, post, filtered, _ = jax.vmap(_forward_backward)(obs, m, pi)
        states, pairs = jax.vmap(_marginals)(m, pi)
        # State at t given records up to t - 1, at this node.
        ahead = jnp.einsum("gts,gtsu->gtu", filtered[:, :-1], m)
        posterior, expected, expected_pairs, predicted = carry
        return (
            posterior + r[:, None, None] * post,
            expected + v[:, None, None] * states,
            expected_pairs + v[:, None, None, None] * pairs,
            predicted + q[:, :-1, None] * ahead,
        ), None

    g, t = obs.shape
    start = (
        jnp.zeros((g, t, n_states)),
        jnp.zeros((g, t, n_states)),
        jnp.zeros((g, t - 1, n_states, n_states)),
        jnp.zeros((g, t - 1, n_states)),
    )
    (posterior, expected, expected_pairs, predicted), _ = jax.lax.scan(
        second_pass, start, (shifts, responsibility, seen_weight, so_far)
    )
    counts = jnp.asarray(prepared["counts"])
    return {
        "log_likelihood": float(jnp.sum(counts * (mix_h - mix_seen))),
        "posterior": np.asarray(posterior),
        "expected_states": np.asarray(expected),
        "expected_pairs": np.asarray(expected_pairs),
        "one_step": np.asarray(predicted),
    }


def census_table(
    prepared: Dict,
    result: Dict,
    years: Sequence[int],
    recent: int = 4,
    subset: Optional[np.ndarray] = None,
):
    """Per-season counts: observed census, its expected value under the model,
    and the model-based splits growth needs. Rows are seasons; values are
    hunters (expected values where marked).

    ``recently_lapsed``: hunters active in at least one of the previous
    ``recent`` seasons, not registered this season and not gone for good
    (expected). Defined only once ``recent`` earlier seasons are on record;
    NaN before. A pool of every lapsed hunter is not estimable from these
    data: hunters lapsed before the records began and never seen again are
    absent, and how many there are rests on the initial weights the fits
    report as not estimable.

    ``subset``: optional boolean mask over the groups, to locate misfit (e.g.
    hunters active in the first season against everyone else).
    """
    obs = prepared["observations"]
    counts = prepared["counts"].astype(float)
    if subset is not None:
        counts = counts * np.asarray(subset, dtype=float)
    post = result["posterior"]
    expected = result["expected_states"]
    pairs = result["expected_pairs"]
    sets = state_sets(post.shape[-1])
    # Probability of each kind of state: summed over the states that make it up.
    post_out = post[..., sets["out"]].sum(axis=-1)
    active = obs > 0
    rows = []
    for t, year in enumerate(years):
        row = {"season": int(year)}
        # ``_sd``: binomial SD of the census around its expected value, hunters
        # independent; (observed - expected) / sd beyond about 3 is misfit.
        for name, code in (("tier1", 1), ("tier2", 2)):
            p = expected[:, t, sets[name]].sum(axis=-1)
            row[name] = counts @ (obs[:, t] == code)
            row[f"{name}_expected"] = counts @ p
            row[f"{name}_sd"] = np.sqrt(counts @ (p * (1 - p)))
        if t > 0:
            before = active[:, :t].any(axis=1)
            stayed = active[:, t] & active[:, t - 1]
            first = active[:, t] & ~before
            row["stayed"] = counts @ stayed
            row["returned"] = counts @ (active[:, t] & ~active[:, t - 1] & before)
            row["first_seen"] = counts @ first
            # A first-time registrant was either new (NEW last season) or had
            # lapsed before the records began (OUT last season). Early on the
            # split hangs on the initial weights (in simulation, a one-SE
            # error in them moved the 2017 split by 8%), so it is reported
            # from the same season as the lapsed pool.
            if t >= recent:
                row["first_seen_new"] = counts @ (first * post[:, t - 1, STATE_NEW])
                row["first_seen_lapsed_before"] = counts @ (first * post_out[:, t - 1])
            else:
                row["first_seen_new"] = row["first_seen_lapsed_before"] = np.nan
            for a_name, a in (("tier1", 1), ("tier2", 2)):
                for b_name, b in (("tier1", 1), ("tier2", 2)):
                    observed = (obs[:, t - 1] == a) & (obs[:, t] == b)
                    p = pairs[:, t - 1][:, sets[a_name]][:, :, sets[b_name]].sum(axis=(1, 2))
                    row[f"{a_name}_to_{b_name}"] = counts @ observed
                    row[f"{a_name}_to_{b_name}_expected"] = counts @ p
                    row[f"{a_name}_to_{b_name}_sd"] = np.sqrt(counts @ (p * (1 - p)))
        if t >= recent:
            window = active[:, t - recent : t].any(axis=1)
            row["recently_lapsed"] = counts @ (window * ~active[:, t] * post_out[:, t])
        else:
            row["recently_lapsed"] = np.nan
        if t > 0:
            # One step ahead, among hunters already seen: last season's status
            # (from the records) against this season's record, predicted from
            # each hunter's own past.
            seen_before = active[:, :t].any(axis=1)
            ahead = result["one_step"][:, t - 1]
            tier1 = ahead[:, sets["tier1"]].sum(axis=-1)
            tier2 = ahead[:, sets["tier2"]].sum(axis=-1)
            predicted = {"tier1": tier1, "tier2": tier2, "none": 1.0 - tier1 - tier2}
            recorded = {"tier1": obs[:, t] == 1, "tier2": obs[:, t] == 2, "none": obs[:, t] == 0}
            previous = {
                "tier1": obs[:, t - 1] == 1,
                "tier2": obs[:, t - 1] == 2,
                "lapsed": seen_before & (obs[:, t - 1] == 0),
            }
            for p_name, was in previous.items():
                weight = counts * was
                for n_name, p in predicted.items():
                    cell = f"next_{p_name}_{n_name}"
                    row[cell] = weight @ recorded[n_name]
                    row[f"{cell}_expected"] = weight @ p
                    row[f"{cell}_sd"] = np.sqrt(weight @ (p * (1 - p)))
        rows.append(row)
    return rows
