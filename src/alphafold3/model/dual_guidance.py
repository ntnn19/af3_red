"""Direction-correct dual guidance and read-only diffusion-update diagnostics.

No reference selection, weight tuning, clipping, or success inference lives here.
Weights are normalized once on the host, never by diffusion-time score validity.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from alphafold3.model import bias
from alphafold3.model import ligand_metrics as lm
from alphafold3.model import pocket_bias as pb


def validate_attraction_options(potential, delta, *, metric, has_attraction):
  """Validate static guidance options before tracing any metric/CA branch."""
  if potential not in ('gaussian', 'pseudo_huber'):
    raise ValueError(f'Unknown attraction_potential: {potential!r}.')
  if potential == 'pseudo_huber':
    if metric != 'bisymrmsd':
      raise ValueError('pseudo_huber attraction requires repulsion_metric=bisymrmsd.')
    if not has_attraction:
      raise ValueError(
          'pseudo_huber requires an attraction role: bias_mode=attract or'
          ' an attraction reference bank in dual mode.')
    if not math.isfinite(delta) or delta <= 0:
      raise ValueError('attraction_huber_delta must be positive and finite.')


def gradients(positions, sets, *, metric, noise_level, bias_tmin, mask,
              ca_mask, chain_id, n_smooth, pocket_enabled=False,
              source='reference', radius=6., falloff=4., softness=.1,
              attraction_potential='gaussian', attraction_huber_delta=1.):
  """Return two signed kernel gradients and attributable structural reasons."""
  if len(sets) != 2 or all(bank is None for bank in sets):
    raise ValueError('dual_reference_sets requires attraction and/or repulsion.')
  if metric == 'biSymRMSD':
    metric = 'bisymrmsd'
  validate_attraction_options(
      attraction_potential, attraction_huber_delta, metric=metric,
      has_attraction=sets[0] is not None)
  components, reasons_by_role = [], {}
  for role, bank in zip(('attract', 'repel'), sets, strict=True):
    if bank is None:
      components.append(jnp.zeros_like(positions))
      continue
    if pocket_enabled or metric != 'ca_rmsd':
      if bank['atom_mask'] is None or bank['context'] is None:
        raise ValueError('Dual ligand guidance requires atom masks and context.')
      args = (positions, bank['positions'], bank['atom_mask'], bank['active'],
              bank['context'], metric, noise_level, bank['sigma'],
              bank['weight'], bias_tmin, softness)
      attraction_kwargs = {}
      if attraction_potential != 'gaussian':
        # The selector belongs only to attraction. Explicitly keep repulsion
        # Gaussian even when both banks are present; preserve old default calls.
        attraction_kwargs['attraction_potential'] = (
            attraction_potential if role == 'attract' else 'gaussian')
        if role == 'attract':
          attraction_kwargs['attraction_huber_delta'] = attraction_huber_delta
      if pocket_enabled:
        if bank['reference_weights'] is None:
          raise ValueError('Dual pocket guidance requires reference weights.')
        component, _, reasons = pb.energy_and_grad(
            *args, reference_weights=bank['reference_weights'], source=source,
            radius=radius, falloff=falloff, mode=role, **attraction_kwargs)
      else:
        component, _, reasons = lm.energy_and_grad(
            *args, mode=role, **attraction_kwargs)
      reasons_by_role[role] = jax.nn.one_hot(
          reasons, len(lm.REASON_NAMES), dtype=jnp.int32)
    else:
      component = bias.bias_grad(
          positions, bank['positions'], mask, ca_mask, bank['active'],
          chain_id, noise_level, n_smooth, bank['sigma'], bank['weight'],
          bias_tmin, reference_residue_mask=bank['residue_mask'], mode=role)
    components.append(component)
  return (*components, reasons_by_role)


def integrate_step(positions, base_grad, net_grad, scale):
  """Use one batched arithmetic path for guided and same-step control updates.

  Separate expressions can be fused/reassociated differently by XLA, yielding
  a false nonzero difference even at zero guidance. Both lanes here execute
  x + scale * (base_grad + guidance), with guidance [net_grad, zero].
  The guided lane is the actual sampler output; no threshold, conditional
  correction, or separate denoiser/trajectory is used.
  """
  contributions = jnp.stack((net_grad, jnp.zeros_like(net_grad)))
  outputs = positions[None] + scale * (base_grad[None] + contributions)
  return outputs[0], outputs[0] - outputs[1]


def displacement_stats(delta, mask):
  """Exact nonzero counts; no arbitrary significance threshold or NaN masking."""
  selected = jnp.where(mask[..., None], delta, 0.)
  # Scale before squaring so representable very small updates do not underflow.
  scale = jnp.max(jnp.abs(selected))
  divisor = jnp.where(scale > 0, scale, 1.)
  atom_sq = jnp.sum(jnp.square(selected / divisor), axis=-1)
  peak = scale * jnp.sqrt(jnp.max(atom_sq))
  rms = scale * jnp.sqrt(
      jnp.sum(atom_sq) / jnp.maximum(jnp.sum(mask), 1))
  finite = (jnp.all(jnp.isfinite(selected))
            & jnp.isfinite(peak) & jnp.isfinite(rms))
  return dict(
      nonzero_steps=(finite & jnp.any(selected != 0)).astype(jnp.int32),
      nonfinite_steps=(~finite).astype(jnp.int32),
      peak_atom_update_A=peak, mean_step_rms_A=rms)


def step_diagnostics(attract_delta, repel_delta, net_delta, realized_delta, mask):
  """Summarize signed contributions, cancellation, and same-step rounding."""
  stats = {
      role: displacement_stats(delta, mask)
      for role, delta in (
          ('attract', attract_delta), ('repel', repel_delta),
          ('net', net_delta), ('realized_net', realized_delta))}
  # RMS scales all norms by the same sqrt(N), so their ratio is unchanged.
  a = stats['attract']['mean_step_rms_A']
  r = stats['repel']['mean_step_rms_A']
  n = stats['net']['mean_step_rms_A']
  denominator = a + r
  cancellation = jnp.where(
      denominator > 0,
      jnp.clip(1. - n / jnp.where(denominator > 0, denominator, 1.), 0., 1.),
      0.)
  # Undefined norms must remain undefined, rather than look like no
  # cancellation. The host serializer preserves these as JSON null.
  cancellation = jnp.where(
      jnp.isfinite(a) & jnp.isfinite(r) & jnp.isfinite(n)
      & jnp.isfinite(denominator), cancellation, jnp.nan)
  return stats, cancellation


def summarize(trace):
  """Reduce scalar traces [steps,samples], not prediction coordinates."""
  return {
      role: {
          name: (jnp.max(values, axis=0) if name == 'peak_atom_update_A'
                 else jnp.mean(values, axis=0) if name == 'mean_step_rms_A'
                 else jnp.sum(values, axis=0))
          for name, values in fields.items()}
      for role, fields in trace.items()}
