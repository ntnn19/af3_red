"""Mapping-conditioned ligand metrics and differentiable guidance energies.

This module deliberately imports only JAX/NumPy and the Python standard library;
it can be imported by file without importing the AlphaFold/native stack.

Coordinates are dense ``[T, A, 3]`` arrays.  ``context`` is an array-only pytree:

* ``ligand_indices[L]``, ``protein_indices[P]`` index flattened dense atoms;
* ``protein_residue_ids[P]`` are contiguous nonnegative IDs (each less than P);
* ``ca_indices[C]``, ``backbone_indices[B]`` index the *protein array*, not the
  dense coordinates.  Backbone means mapped N, CA, C, O atoms;
* ``permutations[S, L]`` reorder model ligand atoms against canonical reference
  order.  Supply every graph automorphism, including the identity;
* optional ``model_atom_mask[T, A]`` excludes absent model atoms (otherwise
  nonfinite coordinates identify absence);
* optional scalar Boolean array ``supported`` can reject unsupported chemistry.

The caller must establish a single, whole, noncovalent heavy-atom ligand,
complete graph/element correspondence and complete automorphism enumeration.
Those chemical facts cannot be inferred from coordinates or these indices.
Protein residue/atom-name correspondence is FIXED: there is no unrestricted
protein atom symmetry, residue or chain permutation search.  Missing reference
protein atoms are excluded and coverage is reported; missing model protein
atoms retain their reference LDDT contacts with zero fulfilled thresholds.
Incomplete model/reference ligands are rejected, not scored as substructures.

BiSyRMSD fits the 4 A *reference* pocket (all mapped atoms in residues with a
mapped heavy atom within 4 A).  It uses >=3 mutually observed, noncollinear CAs,
otherwise mapped backbone atoms.  Proper Kabsch rotations have an analytic
custom JVP, including their effect on ligand residuals.  Unlike differentiating
SVD vectors, this is finite for repeated singular values at identical fits.
Rank-one/nonunique fits are rejected, rather than regularized into a new metric.

Exact LDDT-PLI uses the union of reference/model 6 A contacts and inclusive
0.5/1/2/4 A distance-error thresholds.  Added contacts are distance-scored, not
automatically zero.  The smooth score is explicitly DIFFERENT: sigmoid contact
union weights and even sigmoid threshold windows, with softness in Angstrom.
Best ligand symmetries are selected separately for exact and smooth scores.

``energy_and_grad`` returns +dV/dpositions, NOT a negative force.  The sampler's
negative diffusion timestep gives repulsion.  V is a sum over usable references:
``weight * exp(-min_MSD / (2 * (sigma + noise_level)**2))`` for BiSyRMSD, and
``weight * smooth_LDDT_PLI`` for LDDT.  Both are gated by noise_level > bias_tmin.
There is no displacement broadcast, force smoothing, or RMSD sigma in LDDT.
The legacy CA metric is intentionally outside this module.

Gaussian attraction negates the existing repulsive gradient. Opt-in
``attraction_potential='pseudo_huber'`` instead returns the positive gradient
of a noise-scaled pseudo-Huber well on the SAME minimum squared displacement.
It is supported only for BiSyRMSD attraction and never changes repulsion.
"""

from __future__ import annotations

import enum
from typing import Mapping

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


class ReasonCode(enum.IntEnum):
    """Stable, host-readable reason names for scalar/array diagnostic codes."""

    OK = 0
    INACTIVE = 1
    UNSUPPORTED = 2
    INVALID_MAPPING = 3
    INCOMPLETE_LIGAND = 4
    NO_PROTEIN = 5
    NO_CONTACTS = 6
    DEGENERATE_FIT = 7
    NONFINITE_RESULT = 8
    INVALID_PARAMETER = 9


REASON_NAMES = {int(code): code.name.lower() for code in ReasonCode}


def reason_name(code: int) -> str:
    """Decode a host scalar reason code (not intended for use inside JIT)."""
    return REASON_NAMES.get(int(code), "unknown")


def _metric_name(metric: str) -> str:
    name = metric.lower().replace("_", "")
    if name in ("bisymrmsd", "lddtpli"):
        return name
    raise ValueError(
        f"Unsupported ligand metric {metric!r}; expected bisymrmsd or lddt_pli "
        "(the legacy ca_rmsd path is separate)."
    )


@jax.custom_jvp
def _safe_sqrt(value):
    """Exact nonnegative sqrt, with zero subgradient at its zero endpoint."""
    return jnp.sqrt(jnp.maximum(value, 0))


@_safe_sqrt.defjvp
def _safe_sqrt_jvp(primals, tangents):
    (value,), (tangent,) = primals, tangents
    root = _safe_sqrt(value)
    denominator = jnp.where(value > 0, root, jnp.ones_like(root))
    return root, jnp.where(value > 0, 0.5 * tangent / denominator, 0)


def _norm(delta):
    return _safe_sqrt(jnp.sum(jnp.square(delta), axis=-1))


def _skew(vector):
    x, y, z = vector
    zero = jnp.zeros_like(x)
    return jnp.stack(
        (jnp.stack((zero, -z, y)),
         jnp.stack((z, zero, -x)),
         jnp.stack((-y, x, zero)))
    )


def _rotation_system(rotation, covariance):
    a = rotation.T @ covariance
    a = (a + a.T) * 0.5
    return jnp.trace(a) * jnp.eye(3, dtype=a.dtype) - a


def _stable_system(system):
    eigenvalues = jnp.linalg.eigvalsh(system)
    # A relative condition test is invariant to uniform coordinate scaling.
    tolerance = 64 * jnp.finfo(system.dtype).eps
    return (
        jnp.all(jnp.isfinite(eigenvalues))
        & (eigenvalues[0] > tolerance * jnp.maximum(eigenvalues[-1], 1e-30))
    )


@jax.custom_jvp
def _proper_rotation(covariance):
    """Row-vector proper Kabsch rotation for covariance = model.T @ ref."""
    u, _, vh = jnp.linalg.svd(covariance, full_matrices=False)
    handedness = jnp.where(jnp.linalg.det(u @ vh) < 0, -1, 1)
    correction = jnp.array([1, 1, handedness], dtype=covariance.dtype)
    return (u * correction[None, :]) @ vh


@_proper_rotation.defjvp
def _proper_rotation_jvp(primals, tangents):
    (covariance,), (d_covariance,) = primals, tangents
    rotation = _proper_rotation(covariance)
    # Differentiate stationarity R.T H = symmetric, not singular vectors.
    # If dR = R skew(w), (tr(A) I - A) w = vex(B - B.T),
    # where A = R.T H and B = R.T dH.
    system = _rotation_system(rotation, covariance)
    stable = _stable_system(system)
    b = rotation.T @ d_covariance
    antisymmetric = b - b.T
    rhs = jnp.stack((antisymmetric[2, 1], antisymmetric[0, 2],
                     antisymmetric[1, 0]))
    safe_system = jnp.where(stable, system, jnp.eye(3, dtype=system.dtype))
    angular = jnp.linalg.solve(safe_system, rhs)
    derivative = rotation @ _skew(angular)
    return rotation, jnp.where(stable, derivative, jnp.zeros_like(derivative))


def _shape_check(positions, reference, mask, context):
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [T, A, 3]")
    if reference.shape != positions.shape or mask.shape != positions.shape[:-1]:
        raise ValueError("reference/mask shapes must match positions [T,A,3]/[T,A]")
    for key in ("ligand_indices", "protein_indices", "protein_residue_ids",
                "ca_indices", "backbone_indices"):
        if np.ndim(context[key]) != 1:
            raise ValueError(f"context[{key!r}] must be one-dimensional")
        if not jnp.issubdtype(jnp.asarray(context[key]).dtype, jnp.integer):
            raise ValueError(f"context[{key!r}] must contain integer indices")
    p = np.shape(context["protein_indices"])[0]
    l = np.shape(context["ligand_indices"])[0]
    if np.shape(context["protein_residue_ids"]) != (p,):
        raise ValueError("protein_residue_ids must have length P")
    if (np.ndim(context["permutations"]) != 2
            or np.shape(context["permutations"])[1] != l):
        raise ValueError("permutations must have shape [S, L]")
    if not jnp.issubdtype(jnp.asarray(context["permutations"]).dtype, jnp.integer):
        raise ValueError("permutations must contain integer indices")
    if "model_atom_mask" in context:
        if np.shape(context["model_atom_mask"]) != positions.shape[:-1]:
            raise ValueError("model_atom_mask must have shape [T,A]")
    if "supported" in context and np.shape(context["supported"]) != ():
        raise ValueError("supported must be a scalar Boolean array")


def _all_unique(values):
    return jnp.all(jnp.diff(jnp.sort(values)) != 0)


def _prepare(positions, reference, reference_mask, context):
    """Sanitize BEFORE arithmetic; NaNs must never enter a differentiated op."""
    _shape_check(positions, reference, reference_mask, context)
    dtype = jnp.result_type(positions.dtype, reference.dtype, jnp.float32)
    positions = positions.astype(dtype)
    reference = reference.astype(dtype)
    model_observed = jnp.all(jnp.isfinite(positions), axis=-1)
    if "model_atom_mask" in context:
        model_observed &= jnp.asarray(context["model_atom_mask"], dtype=bool)
    ref_observed = jnp.asarray(reference_mask, dtype=bool)
    ref_observed &= jnp.all(jnp.isfinite(reference), axis=-1)
    model = jnp.where(jnp.isfinite(positions), positions, 0).reshape(-1, 3)
    ref = jnp.where(jnp.isfinite(reference), reference, 0).reshape(-1, 3)
    if model.shape[0] == 0:
        # Only for safe diagnostic gathering; score rejects the empty layout.
        model = jnp.zeros((1, 3), dtype=dtype)
        ref = jnp.zeros((1, 3), dtype=dtype)
        model_observed = ref_observed = jnp.zeros((1,), dtype=bool)
    ligand = jnp.asarray(context["ligand_indices"])
    protein = jnp.asarray(context["protein_indices"])
    residues = jnp.asarray(context["protein_residue_ids"])
    ca = jnp.asarray(context["ca_indices"])
    backbone = jnp.asarray(context["backbone_indices"])
    permutations = jnp.asarray(context["permutations"])
    n, l, p = model.shape[0], ligand.shape[0], protein.shape[0]
    mapping_ok = (
        jnp.all((ligand >= 0) & (ligand < n))
        & jnp.all((protein >= 0) & (protein < n))
        & jnp.all((residues >= 0) & (residues < p))
        & jnp.all((ca >= 0) & (ca < p))
        & jnp.all((backbone >= 0) & (backbone < p))
        & _all_unique(jnp.concatenate((ligand, protein)))
        & _all_unique(ca) & _all_unique(backbone)
        & jnp.all(jnp.sort(permutations, axis=-1) == jnp.arange(l)[None, :])
        & (l > 0) & (p > 0) & (permutations.shape[0] > 0)
    )
    # Clipping makes invalid maps safe even while tracing the invalid branch.
    ligand = jnp.clip(ligand, 0, max(n - 1, 0))
    protein = jnp.clip(protein, 0, max(n - 1, 0))
    model_ligand, ref_ligand = model[ligand], ref[ligand]
    model_protein, ref_protein = model[protein], ref[protein]
    model_ligand_ok, ref_ligand_ok = (
        model_observed.reshape(-1)[ligand], ref_observed.reshape(-1)[ligand]
    )
    model_protein_ok, ref_protein_ok = (
        model_observed.reshape(-1)[protein], ref_observed.reshape(-1)[protein]
    )
    # Excluded finite coordinates can overflow distances/squares before a
    # downstream mask (0 * inf is NaN). Keep observation flags/counts intact;
    # only sanitize computational protein inputs. Retain reference coordinates
    # when the model is missing so its LDDT contacts still count as unfulfilled.
    model_protein = jnp.where(
        (model_protein_ok & ref_protein_ok)[:, None], model_protein, 0)
    ref_protein = jnp.where(ref_protein_ok[:, None], ref_protein, 0)
    supported = jnp.asarray(context.get("supported", True), dtype=bool)
    ligand_ok = jnp.all(model_ligand_ok) & jnp.all(ref_ligand_ok)
    protein_ok = jnp.any(model_protein_ok & ref_protein_ok)
    reason = jnp.where(
        ~supported, int(ReasonCode.UNSUPPORTED),
        jnp.where(~mapping_ok, int(ReasonCode.INVALID_MAPPING),
                  jnp.where(~ligand_ok, int(ReasonCode.INCOMPLETE_LIGAND),
                            jnp.where(~protein_ok, int(ReasonCode.NO_PROTEIN),
                                      int(ReasonCode.OK))))).astype(jnp.int32)
    counts = {
        "ligand_observed": jnp.sum(model_ligand_ok, dtype=jnp.int32),
        "reference_ligand_observed": jnp.sum(ref_ligand_ok, dtype=jnp.int32),
        "protein_observed": jnp.sum(model_protein_ok, dtype=jnp.int32),
        "reference_protein_observed": jnp.sum(ref_protein_ok, dtype=jnp.int32),
        "protein_common": jnp.sum(model_protein_ok & ref_protein_ok,
                                  dtype=jnp.int32),
        "fit_count": jnp.int32(0),
        "reference_contacts": jnp.int32(0),
        "model_contacts": jnp.int32(0),
        "contact_count": jnp.int32(0),
    }
    return (model_ligand, ref_ligand, model_protein, ref_protein,
            model_protein_ok, ref_protein_ok, reason, counts)


def _fit(model, reference, selection):
    weights = selection.astype(model.dtype)
    count = jnp.sum(weights)
    divisor = jnp.maximum(count, 1)
    center = jnp.sum(model * weights[:, None], axis=0) / divisor
    ref_center = jnp.sum(reference * weights[:, None], axis=0) / divisor
    x = jnp.where(selection[:, None], model - center, 0)
    y = jnp.where(selection[:, None], reference - ref_center, 0)
    covariance = x.T @ y
    # Individually noncollinear sets and a unique proper rotation are required.
    x_eigs = jnp.linalg.eigvalsh(x.T @ x)
    y_eigs = jnp.linalg.eigvalsh(y.T @ y)
    tol = 64 * jnp.finfo(model.dtype).eps
    geometry_ok = (
        (count >= 3)
        & (x_eigs[1] > tol * jnp.maximum(x_eigs[2], 1e-30))
        & (y_eigs[1] > tol * jnp.maximum(y_eigs[2], 1e-30))
        & jnp.all(jnp.isfinite(covariance))
    )
    # Avoid even a forward SVD on a nonfinite covariance.
    safe_covariance = jnp.where(jnp.isfinite(covariance), covariance, 0)
    rotation = _proper_rotation(safe_covariance)
    stable = geometry_ok & _stable_system(
        _rotation_system(rotation, safe_covariance))
    return rotation, center, ref_center, stable, count.astype(jnp.int32)


def _bisymrmsd(data, context):
    ml, rl, mp, rp, mo, ro, _, _ = data
    p = mp.shape[0]
    residues = jnp.clip(jnp.asarray(context["protein_residue_ids"]), 0, p - 1)
    nearby = jnp.any(_norm(rp[:, None, :] - rl[None, :, :]) <= 4, axis=1) & ro
    pocket_residues = jnp.zeros(p, dtype=bool).at[residues].max(nearby)
    common_pocket = pocket_residues[residues] & mo & ro

    def fit_selection(indices):
        indices = jnp.clip(jnp.asarray(indices), 0, p - 1)
        allowed = jnp.zeros(p, dtype=bool).at[indices].set(True)
        return _fit(mp, rp, common_pocket & allowed)

    ca_fit = fit_selection(context["ca_indices"])
    # Use the backbone only if the CA fit actually fails the geometry test.
    rotation, center, ref_center, fit_ok, count = lax.cond(
        ca_fit[3], lambda: ca_fit,
        lambda: fit_selection(context["backbone_indices"]))
    permutations = jnp.clip(jnp.asarray(context["permutations"]), 0, ml.shape[0]-1)

    def symmetry_step(best, permutation):
        residual = (ml[permutation] - center) @ rotation + ref_center - rl
        msd = jnp.sum(jnp.square(residual)) / ml.shape[0]
        return jnp.minimum(best, msd), None

    msd, _ = lax.scan(symmetry_step, jnp.asarray(jnp.inf, dtype=ml.dtype),
                     permutations)
    return (_safe_sqrt(msd), _safe_sqrt(msd), msd, fit_ok,
            jnp.int32(ReasonCode.DEGENERATE_FIT),
            {"fit_count": count})


def _lddt_pli(data, context, softness):
    ml, rl, mp, rp, mo, ro, _, _ = data
    ref_distances = _norm(rl[:, None, :] - rp[None, :, :])
    reference_contacts = (ref_distances <= 6) & ro[None, :]
    thresholds = jnp.asarray([0.5, 1, 2, 4], dtype=ml.dtype)
    softness = jnp.asarray(softness, dtype=ml.dtype)
    safe_softness = jnp.where(jnp.isfinite(softness) & (softness > 0), softness, .1)
    ref_weight = jax.nn.sigmoid((6 - ref_distances) / safe_softness) * ro[None, :]
    permutations = jnp.clip(jnp.asarray(context["permutations"]), 0, ml.shape[0]-1)

    def symmetry_step(carry, permutation):
        best_exact, best_smooth, best_contacts, best_model_contacts = carry
        model_distances = _norm(ml[permutation, None, :] - mp[None, :, :])
        model_contacts = (model_distances <= 6) & mo[None, :] & ro[None, :]
        contacts = reference_contacts | model_contacts
        error = model_distances - ref_distances
        fulfilled = jnp.mean(
            (jnp.abs(error)[..., None] <= thresholds).astype(ml.dtype), axis=-1)
        fulfilled *= mo[None, :]
        n_contacts = jnp.sum(contacts, dtype=jnp.int32)
        exact = jnp.sum(contacts * fulfilled) / jnp.maximum(n_contacts, 1)
        model_weight = (
            jax.nn.sigmoid((6 - model_distances) / safe_softness)
            * mo[None, :] * ro[None, :])
        contact_weight = ref_weight + model_weight - ref_weight * model_weight
        # An even, differentiable window for -threshold < distance error < threshold.
        # Unlike sigmoid(threshold - abs(error)), its derivative is zero at identity.
        window = (
            jax.nn.sigmoid((thresholds - error[..., None]) / safe_softness)
            + jax.nn.sigmoid((thresholds + error[..., None]) / safe_softness) - 1)
        smooth_fulfilled = jnp.mean(window, axis=-1) * mo[None, :]
        smooth = (jnp.sum(contact_weight * smooth_fulfilled)
                  / jnp.maximum(jnp.sum(contact_weight), jnp.finfo(ml.dtype).tiny))
        better = exact > best_exact
        return (
            jnp.maximum(best_exact, exact), jnp.maximum(best_smooth, smooth),
            jnp.where(better, n_contacts, best_contacts),
            jnp.where(better, jnp.sum(model_contacts, dtype=jnp.int32),
                      best_model_contacts)), None

    initial = (jnp.asarray(-1., ml.dtype), jnp.asarray(-1., ml.dtype),
               jnp.int32(0), jnp.int32(0))
    # Reverse-mode otherwise saves [S,L,P,4] sigmoid intermediates.  Recompute
    # one symmetry during the backward scan: pair-tensor memory is O(L*P),
    # not O(S*L*P).  The scalar max recurrence and permutation table remain.
    # checkpoint preserves JAX's existing max tie subgradient; no symmetry is
    # omitted and exact/smooth symmetry selection remains independent.
    (exact, smooth, n_contacts, n_model_contacts), _ = lax.scan(
        jax.checkpoint(symmetry_step), initial, permutations)
    return (exact, smooth, jnp.zeros((), dtype=ml.dtype), n_contacts > 0,
            jnp.int32(ReasonCode.NO_CONTACTS),
            {"reference_contacts": jnp.sum(reference_contacts, dtype=jnp.int32),
             "model_contacts": n_model_contacts, "contact_count": n_contacts})


def score(
    positions,
    reference,
    reference_atom_mask,
    context: Mapping[str, object],
    metric: str,
    softness=0.1,
):
    """Return scalar diagnostics for one mapping-conditioned reference.

    ``exact_score``/``smooth_score`` are Angstrom RMSDs for BiSyRMSD, similarities
    in [0,1] for LDDT.  ``min_msd`` is supplied for the BiSy energy.  All invalid
    scores are finite zero sentinels: always inspect ``valid``/``reason_code``.
    Coverage counts are scalar top-level dictionary entries.  ``metric`` is a
    static Python string when this function is jitted.
    """
    metric = _metric_name(metric)
    positions = jnp.asarray(positions)
    reference = jnp.asarray(reference)
    reference_atom_mask = jnp.asarray(reference_atom_mask)
    data = _prepare(positions, reference, reference_atom_mask, context)
    _, _, _, _, _, _, reason, counts = data
    zero = jnp.zeros((), dtype=jnp.result_type(positions, reference, jnp.float32))
    # Empty dimensions must be handled in Python: a traced gather from an empty
    # array is invalid even in a dynamically untaken branch.
    if (positions.shape[0] * positions.shape[1] == 0
            or np.shape(context["ligand_indices"])[0] == 0
            or np.shape(context["protein_indices"])[0] == 0
            or np.shape(context["permutations"])[0] == 0):
        return dict(exact_score=zero, smooth_score=zero, min_msd=zero,
                    valid=jnp.bool_(False),
                    reason_code=jnp.int32(ReasonCode.INVALID_MAPPING), **counts)
    if metric == "lddtpli":
        softness = jnp.asarray(softness)
        reason = jnp.where(
            (reason == 0) & (~jnp.isfinite(softness) | (softness <= 0)),
            jnp.int32(ReasonCode.INVALID_PARAMETER), reason)

    def compute():
        if metric == "bisymrmsd":
            exact, smooth, msd, valid, fail_reason, extra = _bisymrmsd(data, context)
        else:
            exact, smooth, msd, valid, fail_reason, extra = _lddt_pli(
                data, context, softness)
        finite = jnp.isfinite(exact) & jnp.isfinite(smooth) & jnp.isfinite(msd)
        fail_reason = jnp.where(finite, fail_reason,
                                jnp.int32(ReasonCode.NONFINITE_RESULT))
        valid &= finite
        new_counts = {**counts, **extra}
        return dict(
            exact_score=jnp.where(valid, exact, zero),
            smooth_score=jnp.where(valid, smooth, zero),
            min_msd=jnp.where(valid, msd, zero), valid=valid,
            reason_code=jnp.where(valid, jnp.int32(ReasonCode.OK), fail_reason),
            **new_counts)

    def invalid():
        return dict(exact_score=zero, smooth_score=zero, min_msd=zero,
                    valid=jnp.bool_(False), reason_code=reason, **counts)

    return lax.cond(reason == int(ReasonCode.OK), compute, invalid)


@jax.custom_jvp
def _pseudo_huber_scaled(scaled_msd, transition):
    """Rationalized unit well with an analytic squared-distance derivative."""
    radius = jnp.sqrt(scaled_msd)
    hypotenuse = jnp.hypot(transition, radius)
    ratio = transition / hypotenuse
    # Near field avoids c*r overflow for huge c; far field avoids x/c**2
    # overflow (or c/h underflow in the energy) for tiny positive c.
    near = scaled_msd * (ratio / (1 + ratio))
    far = transition * (radius * ((radius / hypotenuse) / (1 + ratio)))
    return jnp.where(transition >= radius, near, far)


@_pseudo_huber_scaled.defjvp
def _pseudo_huber_scaled_jvp(primals, tangents):
    x, c = primals
    dx, dc = tangents
    radius = jnp.sqrt(x)
    hypotenuse = jnp.hypot(c, radius)
    ratio = c / hypotenuse
    derivative_x = .5 * ratio
    derivative_c = radius * ((radius / hypotenuse)**3 / (1 + ratio)**2)
    # In particular, dU/dx=1/2 at x=0. Never differentiate sqrt(x), whose
    # singular derivative would otherwise contaminate identity gradients.
    return _pseudo_huber_scaled(x, c), derivative_x * dx + derivative_c * dc


def pseudo_huber_energy(min_msd, width, weight, transition=1.0):
    """Noise-scaled well, with no differentiated RMSD or zero cancellation.

    Inputs must have nonnegative min_msd/weight and positive width/transition.
    With ``s=width`` and ``c=transition``, this is
    ``weight*c**2*(sqrt(1+min_msd/(c*s)**2)-1)``. The rationalized form retains
    small energies and a finite derivative at zero without differentiating
    through sqrt(min_msd). Its radial derivative approaches weight*c/s.
    This scalar bound is not a bound on Cartesian or diffusion-step updates.
    """
    scaled_msd = min_msd / width / width
    return weight * _pseudo_huber_scaled(scaled_msd, transition)


def energy_and_grad(
    positions,
    references,
    reference_atom_masks,
    active,
    context: Mapping[str, object],
    metric: str,
    noise_level,
    sigma,
    weight,
    bias_tmin,
    softness=0.1,
    mode="repel",
    *,
    attraction_potential="gaussian",
    attraction_huber_delta=1.0,
):
    """Return ``(dV/dpositions, valid[K], reason_code[K])``.

    References are scanned one at a time, differentiating the per-reference
    scalar before accumulating gradients (no history-wide pair tensor or
    reverse-mode history tape).  Inactive, invalid and nonfinite-gradient
    references contribute exactly zero.  Empty banks are valid inputs.  The
    noise/zero-weight gate suppresses energy, not structural score validity.
    Gaussian ``mode='attract'`` returns exactly the negated existing gradient.
    Pseudo-Huber attraction returns +grad(U), for descent under the sampler's
    negative timestep. Selectors must be static configuration under JIT;
    the numerical transition multiplier may also be a scalar array.
    Repulsion ignores these attraction-only settings. Structural validity,
    reason codes and gates are otherwise unchanged.
    """
    metric = _metric_name(metric)
    if mode not in ("repel", "attract"):
        raise ValueError(f"Unknown bias mode: {mode!r}.")
    if attraction_potential not in ("gaussian", "pseudo_huber"):
        raise ValueError(f"Unknown attraction_potential: {attraction_potential!r}.")
    pseudo_huber = mode == "attract" and attraction_potential == "pseudo_huber"
    if pseudo_huber and metric != "bisymrmsd":
        raise ValueError("pseudo_huber attraction requires metric=bisymrmsd.")
    direction = 1.0 if mode == "repel" or pseudo_huber else -1.0
    positions = jnp.asarray(positions)
    references = jnp.asarray(references)
    reference_atom_masks = jnp.asarray(reference_atom_masks)
    active = jnp.asarray(active, dtype=bool)
    if (references.ndim != positions.ndim + 1
            or references.shape[1:] != positions.shape
            or reference_atom_masks.shape != references.shape[:-1]
            or active.shape != (references.shape[0],)):
        raise ValueError("bank shapes must be [K,T,A,3], [K,T,A], and [K]")
    dtype = jnp.result_type(positions, references, jnp.float32)
    positions = positions.astype(dtype)
    references = references.astype(dtype)
    gradient_zero = jnp.zeros_like(positions)
    if references.shape[0] == 0:
        return gradient_zero, jnp.zeros((0,), bool), jnp.zeros((0,), jnp.int32)
    noise_level, sigma, weight, bias_tmin = [
        jnp.asarray(value, dtype=dtype) for value in
        (noise_level, sigma, weight, bias_tmin)]
    parameter_ok = (
        jnp.isfinite(noise_level) & (noise_level >= 0) & jnp.isfinite(weight)
        & (weight >= 0) & jnp.isfinite(bias_tmin))
    width = sigma + noise_level
    if metric == "bisymrmsd":
        parameter_ok &= jnp.isfinite(sigma) & (sigma >= 0) & (width > 0)
    gate = (noise_level > bias_tmin) & (weight > 0)
    safe_width = jnp.where(jnp.isfinite(width) & (width > 0), width, 1)
    safe_weight = jnp.where(jnp.isfinite(weight), weight, 0)
    if pseudo_huber:
        delta = jnp.asarray(attraction_huber_delta, dtype=dtype)
        delta_ok = jnp.isfinite(delta) & (delta > 0)
        parameter_ok &= delta_ok
        safe_delta = jnp.where(delta_ok, delta, 1)

    def reference_step(accumulated, inputs):
        reference, reference_mask, enabled = inputs

        def evaluate():
            def energy(coords):
                result = score(coords, reference, reference_mask, context,
                               metric, softness)

                def usable_energy():
                    if metric == "bisymrmsd":
                        if pseudo_huber:
                            return pseudo_huber_energy(
                                result["min_msd"], safe_width, safe_weight,
                                safe_delta)
                        return safe_weight * jnp.exp(
                            -result["min_msd"] / (2 * jnp.square(safe_width)))
                    return safe_weight * result["smooth_score"]

                value = lax.cond(result["valid"] & gate, usable_energy,
                                 lambda: jnp.zeros((), dtype=dtype))
                return value, (result["valid"], result["reason_code"])

            (_, (valid, reason)), gradient = jax.value_and_grad(
                energy, has_aux=True)(positions)
            gradient = gradient.astype(dtype)
            finite = jnp.all(jnp.isfinite(gradient))
            valid &= finite
            reason = jnp.where(finite, reason,
                               jnp.int32(ReasonCode.NONFINITE_RESULT))
            return jnp.where(valid, gradient, gradient_zero), valid, reason

        def skip():
            reason = jnp.where(enabled, jnp.int32(ReasonCode.INVALID_PARAMETER),
                               jnp.int32(ReasonCode.INACTIVE))
            return gradient_zero, jnp.bool_(False), reason

        gradient, valid, reason = lax.cond(
            enabled & parameter_ok, evaluate, skip)
        candidate = accumulated + gradient
        finite_sum = jnp.all(jnp.isfinite(candidate))
        reason = jnp.where(finite_sum, reason,
                           jnp.int32(ReasonCode.NONFINITE_RESULT))
        return jnp.where(finite_sum, candidate, accumulated), (
            valid & finite_sum, reason)

    gradient, (valid, reasons) = lax.scan(
        reference_step, gradient_zero,
        (references, reference_atom_masks, active))
    return direction * gradient, valid, reasons
