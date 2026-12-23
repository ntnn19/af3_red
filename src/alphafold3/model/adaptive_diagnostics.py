"""Finite-safe host diagnostics, not a measure of docking efficacy."""

import json

import numpy as np

from alphafold3.model import adaptive_guidance
from alphafold3.model import dual_options
from alphafold3.model import ligand_metrics as lm


def update_records(result, seed=None, bank_state=None):
  """Serialize sampler sums; retain structural and realized-update distinctions."""
  diffusion = result.get('diffusion_samples', {})
  stats = diffusion.get('adaptive_bias_diagnostics')
  counts = diffusion.get('adaptive_history_diagnostics')
  if stats is None and counts is None:
    return []
  if stats is None or counts is None:
    raise ValueError('Adaptive diagnostics require both updates and state counts.')
  records = dual_options.update_records(
      {'diffusion_samples': {'dual_bias_diagnostics': stats}}, seed=seed)
  for record in records:
    record['event'] = 'adaptive_bias_update_summary'
  arrays = {name: np.asarray(value) for name, value in counts.items()}
  expected = dict(
      state_counts=len(adaptive_guidance.STATE_NAMES),
      controller_reason_counts=len(lm.REASON_NAMES),
      force_reason_counts=len(lm.REASON_NAMES))
  samples = arrays['state_counts'].shape[0]
  for name, array in arrays.items():
    if (not np.issubdtype(array.dtype, np.integer) or np.any(array < 0)
        or array.shape[:1] != (samples,)):
      raise ValueError('Adaptive counts must be nonnegative integer sample arrays.')
    if name in expected and array.shape != (samples, expected[name]):
      raise ValueError(f'Wrong adaptive {name} shape.')
    if name == 'force_valid_steps' and array.shape != (samples,):
      raise ValueError('Wrong force_valid_steps shape.')
    if name == 'selected_reference_counts' and array.ndim != 2:
      raise ValueError('Wrong selected_reference_counts shape.')
  for sample in range(samples):
    row = dict(
        event='adaptive_history_sample_summary', sample=sample,
        state_counts=dict(zip(
            adaptive_guidance.STATE_NAMES,
            arrays['state_counts'][sample].tolist(), strict=True)),
        force_valid_steps=int(arrays['force_valid_steps'][sample]),
        force_valid_scope='structural_kernel_validity_not_nonzero_drift',
        selected_reference_counts=arrays['selected_reference_counts'][sample].tolist())
    if seed is not None:
      row['seed'] = int(seed)
    for name in ('controller_reason_counts', 'force_reason_counts'):
      row[name] = {
          reason: int(count) for reason, count in zip(
              lm.REASON_NAMES, arrays[name][sample], strict=True) if count}
    if bank_state is not None:
      row.update(snapshot_id=bank_state['snapshot_id'],
                 snapshot_ids=bank_state['snapshot_ids'],
                 snapshot_names=bank_state['snapshot_names'],
                 force_route=bank_state['force_route'])
    records.append(row)
  return records


def print_updates(result):
  for row in update_records(result):
    print('Adaptive history: ' + json.dumps(row, sort_keys=True, allow_nan=False))
