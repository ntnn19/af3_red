"""Host-only validation and reporting for fixed dual-reference guidance."""

import json
import math

import numpy as np


def validate_flags(options):
  """Validate parsed Abseil FlagHolders, respecting explicit flag presence.

  Return whether either new manifest selects dual-reference mode. In particular,
  the legacy history default does not constitute an explicit history request.
  """
  enabled = any(options[name].value is not None
                for name in ('attract_references', 'repel_references'))
  tuning = ('attract_weight', 'repel_weight', 'attract_sigma', 'repel_sigma',
            'reference_normalization')
  if not enabled:
    for name in tuning:
      if options[name].present:
        raise ValueError(
            f'--{name} requires --attract_references or --repel_references.')
    return False
  for name in ('attract_references', 'repel_references'):
    value = options[name].value
    if value is not None and (not isinstance(value, str) or not value.strip()):
      raise ValueError(f'--{name} must be a nonempty manifest path.')
  for name in ('repulsion_references', 'bias_mode', 'bias_weight', 'bias_sigma'):
    if options[name].present:
      raise ValueError(f'Explicit --{name} cannot be combined with dual references.')
  for name in ('bias_history', 'repulsion_from_templates'):
    if options[name].present and options[name].value:
      raise ValueError(f'Explicit --{name}=true cannot be combined with dual references.')
  for name in tuning[:4]:
    value = options[name].value
    minimum = .1 if name.endswith('sigma') else 0.
    if not math.isfinite(value) or value < minimum:
      raise ValueError(f'--{name} must be finite and >= {minimum}.')
  if options['reference_normalization'].value not in ('mean', 'sum'):
    raise ValueError('--reference_normalization must be mean or sum.')
  return True


def update_records(result, seed=None):
  """Return reported sampler contributions, never infer final efficacy.

  Missing diagnostics produce no records. The realized net is a same-step
  finite-precision counterfactual, not a final-trajectory displacement.
  """
  diffusion = result.get('diffusion_samples', {})
  records = []
  sample_count = None
  for role, stats in diffusion.get('dual_bias_diagnostics', {}).items():
    if role not in ('attract', 'repel', 'net', 'realized_net'):
      raise ValueError(f'Unknown dual bias diagnostics role: {role!r}.')
    arrays = {name: np.asarray(stats[name]) for name in (
        'nonzero_steps', 'nonfinite_steps', 'peak_atom_update_A',
        'mean_step_rms_A')}
    for value in arrays.values():
      if value.ndim != 1 or (
          sample_count is not None and len(value) != sample_count):
        raise ValueError('Dual bias diagnostics must be arrays[num_samples].')
      sample_count = len(value)
    for sample in range(sample_count):
      row = dict(
          event='bias_update_summary', role=role, sample=sample,
          scope=('same_step_finite_precision_net_difference'
                 if role == 'realized_net'
                 else 'calculated_guidance_contribution'))
      if seed is not None:
        row['seed'] = int(seed)
      for name, values in arrays.items():
        value = values[sample].item()
        row[name] = value if math.isfinite(value) else None
      records.append(row)
  cancellation = diffusion.get('dual_bias_mean_cancellation_fraction')
  if cancellation is not None:
    cancellation = np.asarray(cancellation)
    if cancellation.ndim != 1 or (
        sample_count is not None and len(cancellation) != sample_count):
      raise ValueError('Dual bias cancellation must be an array[num_samples].')
    for sample, value in enumerate(cancellation):
      row = dict(
          event='bias_cancellation_summary', sample=sample,
          scope='calculated_guidance_contribution',
          mean_cancellation_fraction=(
              float(value) if np.isfinite(value) else None))
      if seed is not None:
        row['seed'] = int(seed)
      records.append(row)
  return records


def print_updates(result):
  """Print one machine-readable line per reported sample/role."""
  for row in update_records(result):
    print('Dual bias update: ' + json.dumps(row, sort_keys=True, allow_nan=False))
