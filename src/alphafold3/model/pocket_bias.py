"""Frozen-region, spatially mobile pocket guidance (not official diagnostics).

The array-only context is the one accepted by :mod:`ligand_metrics`.  Its
protein indices must already select mapped heavy atoms.  Region weights are
per dense token, expanded across mapped atoms of the same protein residue.
All fits use the broad, mutually observed selected scaffold, NEVER the pocket
crop.  ``bisymrmsd`` here is therefore *scaffold_aligned_ligand_rmsd*, not the
reference-pocket-aligned official BiSyRMSD.

During each evaluation, reference/noisy/combined region weights are frozen:
the derivative does not differentiate through a moving region.  The returned
update is the POSITIVE energy gradient followed by positive spatial mobility.
For an individual reference the negative timestep gives frozen-region local
descent, not ascent. Differently preconditioned reference updates need not
descend the sum of energies. Mobility and CA-to-residue translation broadcast
are not in general a global conservative gradient. This mode replaces sequence
smoothing; there is no n_smooth input.

Only JAX/NumPy and the numerical ligand_metrics module are imported.
"""

from __future__ import annotations

from typing import Mapping

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from alphafold3.model import ligand_metrics as lm


ReasonCode = lm.ReasonCode


def _metric_name(metric):
    name = metric.lower().replace("_", "")
    if name not in ("carmsd", "bisymrmsd", "lddtpli"):
        raise ValueError("metric must be ca_rmsd, bisymrmsd, or lddt_pli")
    return name


def _indices(context, positions):
    """Safe indices; callers reject invalid maps using lm._prepare."""
    n = positions.shape[0] * positions.shape[1]
    protein = jnp.clip(jnp.asarray(context["protein_indices"]), 0, max(n - 1, 0))
    p = protein.shape[0]
    residues = jnp.clip(jnp.asarray(context["protein_residue_ids"]), 0, max(p - 1, 0))
    tokens = protein // max(positions.shape[1], 1)
    return protein, residues, tokens


def _region_parameters(radius, falloff):
    radius, falloff = jnp.asarray(radius), jnp.asarray(falloff)
    valid = (jnp.isfinite(radius) & (radius >= 0)
             & jnp.isfinite(falloff) & (falloff > 0))
    return (jnp.where(valid, radius, 6.),
            jnp.where(valid, falloff, 4.), valid)


def pocket_weights(positions, atom_mask, context, radius=6., falloff=4.):
    """Return ``[T]`` heavy-atom min-distance Gaussian region memberships.

    The core is one through ``radius`` Angstrom; beyond it membership is
    ``exp(-(d-radius)**2 / (2*falloff**2))``.  The minimum covers all valid mapped
    protein atoms in a residue and every atom of the selected whole ligand.
    Incomplete ligands, unsupported/invalid maps, invalid region parameters,
    and absent protein return finite zeros.  No literal ligand token is weighted.
    """
    positions, atom_mask = jnp.asarray(positions), jnp.asarray(atom_mask)
    data = lm._prepare(positions, positions, atom_mask, context)
    ml, _, mp, _, mo, ro, reason, _ = data
    dtype = mp.dtype
    zero = jnp.zeros((positions.shape[0],), dtype=dtype)
    if (positions.shape[0] * positions.shape[1] == 0
            or ml.shape[0] == 0 or mp.shape[0] == 0
            or np.shape(context["permutations"])[0] == 0):
        return zero
    radius, falloff, parameter_ok = _region_parameters(radius, falloff)
    _, residues, tokens = _indices(context, positions)
    distance = jnp.min(lm._norm(mp[:, None, :] - ml[None, :, :]), axis=1)
    distance = jnp.where(mo & ro, distance, jnp.inf)
    residue_distance = jnp.full((mp.shape[0],), jnp.inf, dtype=dtype)
    residue_distance = residue_distance.at[residues].min(distance)
    membership = jnp.exp(-jnp.square(
        jnp.maximum(residue_distance[residues] - radius, 0) / falloff) / 2)
    # Invalid/masked atoms cannot create coverage, even if a sibling is nearby.
    membership = jnp.where(mo & ro, membership, 0)
    weights = zero.at[tokens].max(membership)
    return jnp.where((reason == 0) & parameter_ok, weights, zero)


def _scaffold_fit(data, context, *, fallback):
    _, _, mp, rp, mo, ro, _, _ = data
    p = mp.shape[0]

    def fit(indices):
        indices = jnp.clip(jnp.asarray(indices), 0, p - 1)
        allowed = jnp.zeros((p,), bool).at[indices].set(True)
        return lm._fit(mp, rp, mo & ro & allowed)

    ca_fit = fit(context["ca_indices"])
    if not fallback:
        return ca_fit
    return lax.cond(ca_fit[3], lambda: ca_fit,
                    lambda: fit(context["backbone_indices"]))


def _ca_score(data, context, atom_weights):
    _, _, mp, rp, mo, ro, _, _ = data
    rotation, center, ref_center, valid, count = _scaffold_fit(
        data, context, fallback=False)
    ca = jnp.clip(jnp.asarray(context["ca_indices"]), 0, mp.shape[0] - 1)
    allowed = jnp.zeros((mp.shape[0],), bool).at[ca].set(True)
    weights = atom_weights * (mo & ro & allowed)
    denominator = jnp.sum(weights)
    residual = (mp - center) @ rotation + ref_center - rp
    msd = jnp.sum(weights * jnp.sum(jnp.square(residual), axis=-1))
    msd /= jnp.maximum(denominator, jnp.finfo(mp.dtype).tiny)
    covered = denominator > 0
    return (lm._safe_sqrt(msd), lm._safe_sqrt(msd), msd, valid & covered,
            jnp.where(covered, jnp.int32(ReasonCode.DEGENERATE_FIT),
                      jnp.int32(ReasonCode.NO_CONTACTS)),
            {"fit_count": count,
             "weighted_ca_count": jnp.sum(weights > 0, dtype=jnp.int32)})


def _ligand_score(data, context):
    ml, rl, _, _, _, _, _, _ = data
    rotation, center, ref_center, valid, count = _scaffold_fit(
        data, context, fallback=True)
    permutations = jnp.clip(jnp.asarray(context["permutations"]), 0, ml.shape[0]-1)

    def symmetry_step(best, permutation):
        residual = (ml[permutation] - center) @ rotation + ref_center - rl
        return jnp.minimum(best, jnp.sum(jnp.square(residual)) / ml.shape[0]), None

    msd, _ = lax.scan(symmetry_step, jnp.asarray(jnp.inf, ml.dtype), permutations)
    return (lm._safe_sqrt(msd), lm._safe_sqrt(msd), msd, valid,
            jnp.int32(ReasonCode.DEGENERATE_FIT), {"fit_count": count})


def _lddt_score(data, context, atom_weights, softness):
    ml, rl, mp, rp, mo, ro, _, _ = data
    dr = lm._norm(rl[:, None, :] - rp[None, :, :])
    positive = atom_weights > 0
    reference_contacts = (dr <= 6) & ro[None, :] & positive[None, :]
    thresholds = jnp.asarray([.5, 1., 2., 4.], dtype=ml.dtype)
    safe_softness = jnp.where(
        jnp.isfinite(softness) & (softness > 0), softness, .1)
    rw = jax.nn.sigmoid((6 - dr) / safe_softness) * ro[None, :]
    permutations = jnp.clip(jnp.asarray(context["permutations"]), 0, ml.shape[0]-1)

    def symmetry_step(carry, permutation):
        best_exact, best_smooth, best_contacts, best_model, any_coverage = carry
        dm = lm._norm(ml[permutation, None, :] - mp[None, :, :])
        model_contacts = (dm <= 6) & mo[None, :] & ro[None, :] & positive[None, :]
        contacts = reference_contacts | model_contacts
        contact_weights = contacts * atom_weights[None, :]
        error = dm - dr
        fulfilled = jnp.mean(
            (jnp.abs(error)[..., None] <= thresholds).astype(ml.dtype), axis=-1)
        fulfilled *= mo[None, :]
        exact = jnp.sum(contact_weights * fulfilled) / jnp.maximum(
            jnp.sum(contact_weights), jnp.finfo(ml.dtype).tiny)
        mw = (jax.nn.sigmoid((6 - dm) / safe_softness)
              * mo[None, :] * ro[None, :])
        union_weights = (rw + mw - rw * mw) * atom_weights[None, :]
        windows = (jax.nn.sigmoid((thresholds - error[..., None]) / safe_softness)
                   + jax.nn.sigmoid((thresholds + error[..., None]) / safe_softness)
                   - 1)
        smooth_fulfilled = jnp.mean(windows, axis=-1) * mo[None, :]
        smooth = jnp.sum(union_weights * smooth_fulfilled) / jnp.maximum(
            jnp.sum(union_weights), jnp.finfo(ml.dtype).tiny)
        count = jnp.sum(contacts, dtype=jnp.int32)
        better = exact > best_exact
        return (jnp.maximum(best_exact, exact), jnp.maximum(best_smooth, smooth),
                jnp.where(better, count, best_contacts),
                jnp.where(better, jnp.sum(model_contacts, dtype=jnp.int32),
                          best_model),
                any_coverage | (count > 0)), None

    initial = (jnp.asarray(-1., ml.dtype), jnp.asarray(-1., ml.dtype),
               jnp.int32(0), jnp.int32(0), jnp.bool_(False))
    # Recompute pair windows per symmetry during reverse-mode; no S*L*P tape.
    (exact, smooth, contacts, model_contacts, valid), _ = lax.scan(
        jax.checkpoint(symmetry_step), initial, permutations)
    return (exact, smooth, jnp.zeros((), ml.dtype), valid,
            jnp.int32(ReasonCode.NO_CONTACTS),
            {"reference_contacts": jnp.sum(reference_contacts, dtype=jnp.int32),
             "model_contacts": model_contacts, "contact_count": contacts})


def score(positions, reference, reference_atom_mask, context: Mapping[str, object],
          metric, residue_weights, softness=.1):
    """Score one frozen weighted region; invalid results are finite zero sentinels.

    ``ca_rmsd`` is normalized weighted CA RMSD after independent broad CA fit.
    ``bisymrmsd`` is symmetry-min scaffold_aligned_ligand_rmsd (broad CA fit,
    backbone fallback). ``lddt_pli`` weights BOTH contact sums and denominator;
    exact/smooth symmetry winners are independent.  These are guidance scores,
    not replacements for the official diagnostics in ligand_metrics.

    CA scoring needs reference protein, not reference ligand. A noisy-region
    caller can therefore guide against an apo reference. Weights are treated as
    supplied constants; ``energy_and_grad`` freezes moving-region weights.
    """
    metric = _metric_name(metric)
    positions, reference = jnp.asarray(positions), jnp.asarray(reference)
    reference_atom_mask = jnp.asarray(reference_atom_mask)
    data = lm._prepare(positions, reference, reference_atom_mask, context)
    _, _, mp, _, mo, ro, reason, counts = data
    dtype = mp.dtype
    weights = jnp.asarray(residue_weights, dtype=dtype)
    if weights.shape != positions.shape[:1]:
        raise ValueError("residue_weights must have shape [T]")
    zero = jnp.zeros((), dtype)
    counts = {**counts, "weighted_protein_count": jnp.int32(0),
              "weighted_ca_count": jnp.int32(0)}

    def invalid(code, coverage=counts):
        return dict(exact_score=zero, smooth_score=zero, min_msd=zero,
                    valid=jnp.bool_(False), reason_code=code, **coverage)

    if (positions.shape[0] * positions.shape[1] == 0
            or mp.shape[0] == 0
            or np.shape(context["ligand_indices"])[0] == 0
            or np.shape(context["permutations"])[0] == 0):
        return invalid(jnp.int32(ReasonCode.INVALID_MAPPING))
    if metric == "carmsd":
        reason = jnp.where(
            reason == int(ReasonCode.INCOMPLETE_LIGAND),
            jnp.where(jnp.any(mo & ro), jnp.int32(ReasonCode.OK),
                      jnp.int32(ReasonCode.NO_PROTEIN)), reason)
    parameters_ok = jnp.all(jnp.isfinite(weights) & (weights >= 0) & (weights <= 1))
    safe_weights = jnp.where(jnp.isfinite(weights), jnp.clip(weights, 0, 1), 0)
    _, _, tokens = _indices(context, positions)
    atom_weights = safe_weights[tokens] * ro
    counts["weighted_protein_count"] = jnp.sum(
        (atom_weights > 0) & mo & ro, dtype=jnp.int32)
    if metric == "lddtpli":
        softness = jnp.asarray(softness, dtype=dtype)
        parameters_ok &= jnp.isfinite(softness) & (softness > 0)
    reason = jnp.where(
        (reason == 0) & ~parameters_ok,
        jnp.int32(ReasonCode.INVALID_PARAMETER), reason)
    reason = jnp.where(
        (reason == 0) & ~jnp.any((atom_weights > 0) & mo & ro),
        jnp.int32(ReasonCode.NO_CONTACTS), reason)

    def compute():
        if metric == "carmsd":
            exact, smooth, msd, valid, fail_reason, extra = _ca_score(
                data, context, atom_weights)
        elif metric == "bisymrmsd":
            exact, smooth, msd, valid, fail_reason, extra = _ligand_score(
                data, context)
        else:
            exact, smooth, msd, valid, fail_reason, extra = _lddt_score(
                data, context, atom_weights, softness)
        finite = jnp.isfinite(exact) & jnp.isfinite(smooth) & jnp.isfinite(msd)
        valid &= finite
        return dict(exact_score=jnp.where(valid, exact, zero),
                    smooth_score=jnp.where(valid, smooth, zero),
                    min_msd=jnp.where(valid, msd, zero), valid=valid,
                    reason_code=jnp.where(
                        valid, jnp.int32(ReasonCode.OK),
                        jnp.where(finite, fail_reason,
                                  jnp.int32(ReasonCode.NONFINITE_RESULT))),
                    **{**counts, **extra})

    return lax.cond(reason == 0, compute, lambda: invalid(reason, counts))


def _mobility(gradient, positions, reference, reference_mask, context,
              metric, weights):
    """Apply one reference's mobility before bank summation."""
    protein, residues, tokens = _indices(context, positions)
    n = positions.shape[0] * positions.shape[1]
    if n == 0 or protein.shape[0] == 0:
        return jnp.zeros_like(positions)
    current_ok = jnp.all(jnp.isfinite(positions), axis=-1)
    current_ok &= jnp.asarray(context.get(
        "model_atom_mask", jnp.ones(positions.shape[:-1], bool)), dtype=bool)
    ref_ok = (jnp.asarray(reference_mask, bool)
              & jnp.all(jnp.isfinite(reference), axis=-1))
    common = current_ok.reshape(-1)[protein] & ref_ok.reshape(-1)[protein]
    atom_weight = weights[tokens]
    flat_gradient = gradient.reshape(-1, 3)
    output = jnp.zeros_like(flat_gradient)
    if metric == "carmsd":
        p = protein.shape[0]
        ca = jnp.clip(jnp.asarray(context["ca_indices"]), 0, p - 1)
        ca_common = common[ca]
        # There is one mapped CA per protein residue in a valid host context.
        # Averaging also keeps duplicated residue IDs deterministic.
        values = flat_gradient[protein[ca]] * ca_common[:, None]
        residue_gradient = jnp.zeros((p, 3), gradient.dtype).at[residues[ca]].add(values)
        ca_count = jnp.zeros((p,), gradient.dtype).at[residues[ca]].add(ca_common)
        residue_gradient /= jnp.maximum(ca_count[:, None], 1)
        token_residue = jnp.zeros((positions.shape[0],), jnp.int32)
        token_residue = token_residue.at[tokens].set(residues)
        selected = jnp.zeros((positions.shape[0],), bool).at[tokens].set(True)
        displacement = residue_gradient[token_residue] * weights[:, None]
        output = jnp.broadcast_to(
            displacement[:, None, :], positions.shape).reshape(-1, 3)
        output = jnp.where((current_ok & selected[:, None])[..., None].reshape(n, 1),
                           output, 0)
    else:
        moved = flat_gradient[protein] * atom_weight[:, None]
        output = output.at[protein].set(jnp.where(common[:, None], moved, 0))
        ligand = jnp.clip(jnp.asarray(context["ligand_indices"]), 0, n - 1)
        output = output.at[ligand].set(jnp.where(
            (current_ok.reshape(-1)[ligand] & ref_ok.reshape(-1)[ligand])[:, None],
            flat_gradient[ligand], 0))
    return output.reshape(positions.shape)


def energy_and_grad(positions, references, reference_atom_masks, active,
                    context: Mapping[str, object], metric, noise_level, sigma,
                    weight, bias_tmin, softness=.1, *, reference_weights,
                    source="reference", radius=6., falloff=4.,
                    mode="repel", attraction_potential="gaussian",
                    attraction_huber_delta=1.0):
    """Return ``(update[T,A,3], valid[K], reason[K])`` with positive drift sign.

    Region sources: cached reference, current noisy ligand geometry (computed
    once), or union ``1-(1-reference)*(1-noisy)``. Combined/reference require a
    positive cached region; noisy/combined require the current whole ligand.
    All memberships are restricted to reference-observed selected protein.
    ``stop_gradient`` freezes memberships for each scalar derivative. CA/BiSy
    use ``weight*exp(-min_msd/(2*(sigma+noise_level)**2))``; LDDT uses
    ``weight*smooth_score`` and ignores sigma. Zero-weight/noise gates do not
    change structural validity. Inactive and empty banks produce no forces.

    Reference scalars are differentiated *inside* a forward scan, with mobility
    applied before summation, avoiding a K-reference reverse-mode tape.

    Gaussian ``mode='attract'`` returns exactly the negated existing update.
    For ``bisymrmsd`` only, opt-in pseudo-Huber attraction applies the same
    mobility to +grad(U), for descent under the sampler's negative timestep.
    Its noise scaling is shared with ligand_metrics.pseudo_huber_energy.
    Repulsion is unchanged. Region computation, gates and validity remain.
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
    if source not in ("reference", "noisy", "combined"):
        raise ValueError("source must be reference, noisy, or combined")
    positions, references = jnp.asarray(positions), jnp.asarray(references)
    reference_atom_masks = jnp.asarray(reference_atom_masks)
    active = jnp.asarray(active, dtype=bool)
    reference_weights = jnp.asarray(reference_weights)
    if (positions.ndim != 3 or positions.shape[-1] != 3
            or references.ndim != positions.ndim + 1
            or references.shape[1:] != positions.shape
            or reference_atom_masks.shape != references.shape[:-1]
            or active.shape != references.shape[:1]
            or reference_weights.shape != (references.shape[0], positions.shape[0])):
        raise ValueError("expected positions [T,A,3], bank [K,T,A,3], masks "
                         "[K,T,A], active [K], reference_weights [K,T]")
    dtype = jnp.result_type(positions, references, jnp.float32)
    positions, references = positions.astype(dtype), references.astype(dtype)
    zero = jnp.zeros_like(positions)
    if references.shape[0] == 0:
        return zero, jnp.zeros((0,), bool), jnp.zeros((0,), jnp.int32)
    noise_level, sigma, weight, bias_tmin = [
        jnp.asarray(x, dtype=dtype) for x in (noise_level, sigma, weight, bias_tmin)]
    _, _, region_ok = _region_parameters(radius, falloff)
    parameter_ok = (jnp.isfinite(noise_level) & (noise_level >= 0)
                    & jnp.isfinite(weight) & (weight >= 0)
                    & jnp.isfinite(bias_tmin) & region_ok)
    width = sigma + noise_level
    if metric != "lddtpli":
        parameter_ok &= jnp.isfinite(sigma) & (sigma >= 0) & (width > 0)
    safe_width = jnp.where(jnp.isfinite(width) & (width > 0), width, 1)
    safe_weight = jnp.where(jnp.isfinite(weight), weight, 0)
    if pseudo_huber:
        delta = jnp.asarray(attraction_huber_delta, dtype=dtype)
        delta_ok = jnp.isfinite(delta) & (delta > 0)
        parameter_ok &= delta_ok
        safe_delta = jnp.where(delta_ok, delta, 1)
    gate = (noise_level > bias_tmin) & (weight > 0)
    _, _, tokens = _indices(context, positions)
    if source in ("noisy", "combined"):
        mask = jnp.asarray(context.get(
            "model_atom_mask", jnp.ones(positions.shape[:-1], bool)), dtype=bool)
        noisy_weights = lax.stop_gradient(
            pocket_weights(positions, mask, context, radius, falloff))
        noisy_reason = lm._prepare(positions, positions, mask, context)[6]
    else:
        noisy_weights, noisy_reason = jnp.zeros((positions.shape[0],), dtype), jnp.int32(0)

    def reference_step(accumulated, inputs):
        reference, reference_mask, enabled, cached_weights = inputs
        cache_ok = jnp.all(jnp.isfinite(cached_weights)
                           & (cached_weights >= 0) & (cached_weights <= 1))
        if source == "noisy":
            cache_ok = jnp.bool_(True)

        def evaluate():
            ref_observed = (reference_mask.astype(bool)
                            & jnp.all(jnp.isfinite(reference), axis=-1))
            protein, _, _ = _indices(context, positions)
            # Static empty maps must not gather from an empty dense layout.
            if positions.shape[0] * positions.shape[1] == 0:
                coverage = jnp.zeros((positions.shape[0],), bool)
            else:
                coverage = jnp.zeros((positions.shape[0],), bool).at[tokens].max(
                    ref_observed.reshape(-1)[protein])
            cached = jnp.where(jnp.isfinite(cached_weights),
                               jnp.clip(cached_weights, 0, 1), 0).astype(dtype)
            if source == "reference":
                region = cached
            elif source == "noisy":
                region = noisy_weights
            else:
                region = 1 - (1 - cached) * (1 - noisy_weights)
            region = lax.stop_gradient(region * coverage)
            positive_cache = jnp.any(cached * coverage > 0)

            def energy(coords):
                result = score(coords, reference, reference_mask, context,
                               metric, region, softness)
                valid, reason = result["valid"], result["reason_code"]
                if source in ("reference", "combined"):
                    reason = jnp.where(
                        valid & ~positive_cache, jnp.int32(ReasonCode.NO_CONTACTS), reason)
                    valid &= positive_cache
                if source in ("noisy", "combined"):
                    reason = jnp.where(
                        noisy_reason != 0, noisy_reason, reason)
                    valid &= noisy_reason == 0

                def usable():
                    if metric == "lddtpli":
                        return safe_weight * result["smooth_score"]
                    if pseudo_huber:
                        return lm.pseudo_huber_energy(
                            result["min_msd"], safe_width, safe_weight, safe_delta)
                    return safe_weight * jnp.exp(
                        -result["min_msd"] / (2 * jnp.square(safe_width)))

                value = lax.cond(valid & gate, usable,
                                 lambda: jnp.zeros((), dtype))
                return value, (valid, reason)

            (_, (valid, reason)), gradient = jax.value_and_grad(
                energy, has_aux=True)(positions)
            gradient = gradient.astype(dtype)
            finite_raw = jnp.all(jnp.isfinite(gradient))
            update = _mobility(gradient, positions, reference, reference_mask,
                               context, metric, region)
            finite = finite_raw & jnp.all(jnp.isfinite(update))
            reason = jnp.where(finite, reason, jnp.int32(ReasonCode.NONFINITE_RESULT))
            return jnp.where(valid & finite, update, zero), valid & finite, reason

        def skip():
            return (zero, jnp.bool_(False),
                    jnp.where(enabled, jnp.int32(ReasonCode.INVALID_PARAMETER),
                              jnp.int32(ReasonCode.INACTIVE)))

        update, valid, reason = lax.cond(
            enabled & parameter_ok & cache_ok, evaluate, skip)
        candidate = accumulated + update
        finite = jnp.all(jnp.isfinite(candidate))
        return jnp.where(finite, candidate, accumulated), (
            valid & finite,
            jnp.where(finite, reason, jnp.int32(ReasonCode.NONFINITE_RESULT)))

    update, (valid, reasons) = lax.scan(
        reference_step, zero,
        (references, reference_atom_masks, active, reference_weights))
    return direction * update, valid, reasons
