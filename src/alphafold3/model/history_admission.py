"""Host-only admission of completed models as future generated references.

This never gates the force on a current diffusion sample. BiSyRMSD comparisons
are directed candidate-to-active-first-seed-anchor, with the unchanged standard
scorer, reference masks and ligand permutations. Invalid zero sentinels never
pass a cutoff. Fixed references and subsequent history cannot become anchors.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from alphafold3.model import ligand_metrics as lm


def resolve_metric(requested, repulsion_metric):
  if requested not in ('auto', 'ca_rmsd', 'bisymrmsd'):
    raise ValueError('history_admission_metric must be auto, ca_rmsd, or bisymrmsd.')
  metric = {'biSymRMSD': 'bisymrmsd'}.get(repulsion_metric, repulsion_metric)
  if metric not in ('ca_rmsd', 'bisymrmsd', 'lddt_pli'):
    raise ValueError(f'Unknown repulsion metric: {repulsion_metric!r}.')
  resolved = ('bisymrmsd' if metric == 'bisymrmsd' else 'ca_rmsd'
              ) if requested == 'auto' else requested
  if resolved == 'bisymrmsd' and metric != 'bisymrmsd':
    raise ValueError('BiSyRMSD history admission requires '
                     '--repulsion_metric=bisymrmsd.')
  return resolved


def validate_cutoff(value):
  if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
      or not math.isfinite(value) or value < 0):
    raise ValueError('History admission cut_rmsd must be finite and nonnegative.')
  return float(value)


def configure(bank, metric='ca_rmsd', restrict=True, cutoff=.5):
  """Configure a bank; internal API defaults preserve pre-extension behavior."""
  if not isinstance(restrict, (bool, np.bool_)):
    raise ValueError('History admission restriction must be boolean.')
  bank.history_admission_metric = resolve_metric(metric, bank.metric)
  bank.history_admission_restrict = bool(restrict)
  bank.history_admission_cutoff = validate_cutoff(cutoff)


def record_base(bank):
  return dict(
      admission_metric=bank.history_admission_metric,
      admission_restrict=bank.history_admission_restrict,
      admission_cutoff_A=bank.history_admission_cutoff,
      admission_scope='completed_model_future_reference_not_current_force_gate',
      admission_comparison='candidate_to_first_seed_anchor',
      admission_stage='basic_eligibility',
      admission_best_distance_A=None,
      admission_best_anchor=None,
      admission_anchors=[])


def decide(bank, candidate, *, seed_index, legacy_admitted=True):
  """Return (accepted, reason, JSON-safe details) after basic eligibility.

  The caller must check complete finite coordinates and the existing self-score
  first. The first completed seed bootstraps eligible anchors without comparing
  a sample to itself. Subsequent comparisons only inspect preexisting anchors.
  The CA compatibility path consumes the original sampler's returned flag.
  """
  details = record_base(bank)
  if seed_index == 0:
    details['admission_stage'] = 'first_seed_bootstrap'
    return True, None, details
  if not bank.history_admission_restrict:
    details['admission_stage'] = 'restriction_disabled'
    return True, None, details
  if bank.history_admission_metric == 'ca_rmsd':
    details['admission_stage'] = 'legacy_CA_history_flag'
    return (bool(legacy_admitted),
            None if legacy_admitted else 'CA_history_admission_restriction',
            details)

  details['admission_stage'] = 'first_seed_bisymrmsd'
  anchors = np.flatnonzero(bank.active & bank.history_anchor_mask)
  # Explicit bounds also protect against malformed anchor masks supplied by
  # external callers: fixed and later references are never admission anchors.
  anchors = anchors[(anchors >= bank.external_count) & (
      anchors < bank.external_count + bank.num_samples)]
  if not len(anchors):
    return False, 'no_active_first_seed_anchors', details
  if bank._history_admission_scorer is None:
    import jax
    context = dict(bank.context)
    bank._history_admission_scorer = jax.jit(
        lambda model, reference, reference_mask, model_mask: lm.score(
            model, reference, reference_mask,
            {**context, 'model_atom_mask': model_mask}, 'bisymrmsd',
            bank.softness))
  model_mask = bank._target_mask & np.all(np.isfinite(candidate), axis=-1)
  valid_scores = []
  for slot in anchors:
    row = dict(slot=int(slot), reference=bank.names[slot],
               valid=False, distance_A=None, reason=None)
    try:
      score = {key: np.asarray(value) for key, value in
               bank._history_admission_scorer(
                   candidate, bank.positions[slot], bank.atom_mask[slot],
                   model_mask).items()}
      distance = float(score['exact_score'])
      valid = bool(score['valid']) and math.isfinite(distance) and distance >= 0
      row['valid'] = valid
      row['reason'] = (None if valid else
                       lm.reason_name(int(score['reason_code']))
                       if not bool(score['valid']) else 'nonfinite_or_negative_distance')
      if valid:
        row['distance_A'] = distance
        valid_scores.append((distance, int(slot)))
      row['coverage'] = {
          key: int(score[key]) for key in
          ('fit_count', 'ligand_observed', 'reference_ligand_observed',
           'protein_common') if key in score}
    except (ValueError, RuntimeError) as exc:
      row['reason'] = f'scoring failed: {exc}'
    details['admission_anchors'].append(row)
  if not valid_scores:
    return False, 'no_valid_first_seed_bisymrmsd', details
  distance, slot = min(valid_scores)
  details.update(admission_best_distance_A=distance,
                 admission_best_anchor=bank.names[slot])
  accepted = distance < bank.history_admission_cutoff
  return (accepted, None if accepted else 'BiSyRMSD_history_admission_restriction',
          details)
