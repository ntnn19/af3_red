"""Per-sample adaptive controller over a frozen completed-seed history.

Classification always uses standard, directed candidate-to-reference BiSyRMSD.
The force is the existing Gaussian kernel, not a new distance potential:
warmup sums repulsion over active references; ready steps use one reference at
full weight, without changing sigma. Pocket alignment/region selection remains
independent of the controller metric. Engineering defaults are not calibrated
claims about biological efficacy.
"""

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp

from alphafold3.model import ligand_metrics as lm
from alphafold3.model import pocket_bias as pb


STATE_NAMES = (
    "gated", "warmup_repel", "repel", "neutral", "attract", "no_valid",
    "uncalibrated",
)
_GATED, _WARMUP, _REPEL, _NEUTRAL, _ATTRACT, _NO_VALID, _UNCALIBRATED = range(7)


def classify(distances, valid, radii, calibrated, near_ratio, far_ratio):
    """Return ``(state_code, selected_index)`` for a nonempty slot array.

    ``valid`` must already exclude inactive slots. Nonfinite/negative distances
    are additionally excluded here; invalid zero sentinels cannot win. Ties use
    the first slot, matching the bank's stable admission order. No valid slot
    returns index -1. An uncalibrated nearest slot is *not* replaced by a more
    distant calibrated slot. Controller inputs/outputs are nondifferentiable.
    """
    distances, valid, radii, calibrated, near_ratio, far_ratio = (
        lax.stop_gradient(jnp.asarray(value)) for value in
        (distances, valid, radii, calibrated, near_ratio, far_ratio))
    valid = valid.astype(bool) & jnp.isfinite(distances) & (distances >= 0)
    nearest = jnp.argmin(jnp.where(valid, distances, jnp.inf))
    has_valid = jnp.any(valid)
    radius = radii[nearest]
    usable_radius = calibrated[nearest] & jnp.isfinite(radius) & (radius > 0)
    state = jnp.where(
        distances[nearest] <= near_ratio * radius, _REPEL,
        jnp.where(distances[nearest] >= far_ratio * radius, _ATTRACT, _NEUTRAL))
    state = jnp.where(
        has_valid, jnp.where(usable_radius, state, _UNCALIBRATED), _NO_VALID)
    return state.astype(jnp.int32), jnp.where(has_valid, nearest, -1).astype(
        jnp.int32)


def _reason_counts(reasons, attempted):
    return jnp.sum(
        jax.nn.one_hot(reasons, len(lm.REASON_NAMES), dtype=jnp.int32)
        * attempted[:, None], axis=0, dtype=jnp.int32)


def gradients(
    positions, bank, *, noise_level, bias_tmin, sigma, weight,
    pocket_enabled=False, source="reference", radius=6., falloff=4., softness=.1,
):
    """Return ``(attract_grad, repel_grad, info)`` for one noisy sample.

    ``bank`` is an AdaptiveHistoryBank payload with capacity >= 1. When jitted,
    ``pocket_enabled`` and ``source`` are static Python options. Bank coordinates,
    decisions, and scalar controls are frozen; force differentiation is only
    with respect to current positions inside the existing kernel.

    All info leaves are fixed-shape int32 arrays, additive across steps:
    state_counts [7], controller_reason_counts/force_reason_counts [reasons],
    selected_reference_counts [capacity], force_valid_steps []. Controller
    reasons count active references actually scored on ready, ungated steps.
    Force reasons count active references passed to the force kernel; validity
    is structural kernel validity, never an assertion of nonzero/applied drift.
    Neutrals and gated steps do not evaluate force kernels. Empty warmup is
    no_valid; nonempty warmup stays warmup_repel even if its forces are invalid.
    """
    bank = jax.tree.map(lambda x: lax.stop_gradient(jnp.asarray(x)), bank)
    positions = jnp.asarray(positions)
    references = bank["positions"]
    capacity = references.shape[0]
    if capacity < 1:
        raise ValueError("adaptive bank capacity must be at least one")
    dtype = jnp.result_type(positions, references, jnp.float32)
    positions = positions.astype(dtype)
    noise_level, bias_tmin, sigma, weight, radius, falloff, softness = (
        lax.stop_gradient(jnp.asarray(value, dtype=dtype)) for value in
        (noise_level, bias_tmin, sigma, weight, radius, falloff, softness))
    active = bank["active"].astype(bool)
    zero = jnp.zeros_like(positions)
    reason_zero = jnp.zeros((len(lm.REASON_NAMES),), jnp.int32)
    selected_zero = jnp.zeros((capacity,), jnp.int32)

    def info(state, controller=reason_zero, force=reason_zero,
             selected=selected_zero, force_valid=jnp.int32(0)):
        return dict(
            state_counts=jax.nn.one_hot(
                state, len(STATE_NAMES), dtype=jnp.int32),
            controller_reason_counts=controller, force_reason_counts=force,
            selected_reference_counts=selected, force_valid_steps=force_valid)

    def force(refs, masks, enabled, weights):
        options = dict(
            noise_level=noise_level, bias_tmin=bias_tmin, sigma=sigma,
            weight=weight, softness=softness)
        if pocket_enabled:
            return pb.energy_and_grad(
                positions, refs, masks, enabled, bank["context"], "bisymrmsd",
                reference_weights=weights, source=source, radius=radius,
                falloff=falloff, **options)
        return lm.energy_and_grad(
            positions, refs, masks, enabled, bank["context"], "bisymrmsd",
            **options)

    def warmup():
        def evaluate():
            gradient, valid, reasons = force(
                references, bank["atom_mask"], active, bank["reference_weights"])
            return zero, gradient, info(
                _WARMUP, force=_reason_counts(reasons, active),
                force_valid=jnp.any(valid & active).astype(jnp.int32))

        return lax.cond(
            jnp.any(active), evaluate, lambda: (zero, zero, info(_NO_VALID)))

    def ready():
        def score_reference(_, inputs):
            reference, mask, enabled = inputs

            def evaluate():
                result = lm.score(
                    lax.stop_gradient(positions), reference, mask,
                    bank["context"], "bisymrmsd", softness)
                return (result["exact_score"], result["valid"],
                        result["reason_code"])

            result = lax.cond(
                enabled, evaluate,
                lambda: (jnp.zeros((), dtype), jnp.bool_(False),
                         jnp.int32(lm.ReasonCode.INACTIVE)))
            return None, result

        _, (distances, valid, reasons) = lax.scan(
            score_reference, None, (references, bank["atom_mask"], active))
        state, selected = classify(
            distances, active & valid, bank["radii"], bank["calibrated"],
            bank["near_ratio"], bank["far_ratio"])
        selected_counts = jax.nn.one_hot(
            selected, capacity, dtype=jnp.int32)
        controller_counts = _reason_counts(reasons, active)

        def evaluate():
            # Gather BEFORE entering the force kernel: ready mode never scans
            # capacity force references to discard all but one afterwards.
            index = jnp.maximum(selected, 0)
            gradient, force_valid, force_reasons = force(
                references[index][None], bank["atom_mask"][index][None],
                jnp.ones((1,), bool), bank["reference_weights"][index][None])
            return (
                jnp.where(state == _ATTRACT, -gradient, zero),
                jnp.where(state == _REPEL, gradient, zero),
                _reason_counts(force_reasons, jnp.ones((1,), bool)),
                jnp.any(force_valid).astype(jnp.int32))

        attract, repel, force_counts, force_valid = lax.cond(
            (state == _REPEL) | (state == _ATTRACT), evaluate,
            lambda: (zero, zero, reason_zero, jnp.int32(0)))
        return attract, repel, info(
            state, controller=controller_counts, force=force_counts,
            selected=selected_counts, force_valid=force_valid)

    return lax.cond(
        (noise_level > bias_tmin) & (weight > 0),
        lambda: lax.cond(bank["ready"].astype(bool), ready, warmup),
        lambda: (zero, zero, info(_GATED)))
