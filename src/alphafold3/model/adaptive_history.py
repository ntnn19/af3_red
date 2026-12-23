"""Host-side bounded snapshots over the unchanged completed-seed history.

All controller comparisons use standard directed BiSyRMSD, even for pocket
forces. ``DirectedPairScorer.score_pairs`` is also a small public pilot/test API:
it accepts history positions [N,T,A,3], observed masks [N,T,A], and an iterable
of ordered (candidate, reference) indices, returning (distances, valid) [P].
Only batch_size coordinate pairs are gathered at once. Invalid finite-zero
sentinels must always be interpreted using the returned validity array.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model import ligand_metrics as lm
from alphafold3.model import ligand_references as lr
from alphafold3.model import pocket_references as pr
from alphafold3.model.adaptive_options import Options


class DirectedPairScorer:
  """One cached JIT per scorer/context/layout, reused across completed seeds.

  batch_size=1 uses a scalar JIT; larger sizes use jit(vmap(scalar_score)).
  The final batch is padded and explicitly masked. Context arrays are frozen
  copies; the candidate's observed atom mask overrides model_atom_mask.
  ``evaluated_pairs`` counts real (not padded) work, including invalid scores.
  """

  def __init__(self, context, batch_size=8, softness=.1):
    if (isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
      raise ValueError('batch_size must be a positive integer.')
    self.batch_size = int(batch_size)
    self.context = {key: np.array(value, copy=True)
                    for key, value in context.items()}
    self.evaluated_pairs = 0

    def scalar(candidate, reference, candidate_mask, reference_mask, enabled):
      result = lm.score(
          candidate, reference, reference_mask,
          {**self.context, 'model_atom_mask': candidate_mask},
          'bisymrmsd', softness)
      valid = (enabled & result['valid']
               & jnp.isfinite(result['exact_score'])
               & (result['exact_score'] >= 0))
      return jnp.where(valid, result['exact_score'], 0.), valid

    self._compiled = jax.jit(
        scalar if self.batch_size == 1 else jax.vmap(scalar))

  def score_pairs(self, positions, atom_masks, pairs: Iterable[tuple[int, int]]):
    """Return ordered distances/validity; stream pair indices in bounded chunks."""
    if (np.ndim(positions) != 4 or np.shape(positions)[-1] != 3
        or np.shape(atom_masks) != np.shape(positions)[:-1]):
      raise ValueError('Expected positions [N,T,A,3] and atom_masks [N,T,A].')
    iterator = iter(pairs)
    distances, validity = [], []
    while chunk := list(itertools.islice(iterator, self.batch_size)):
      indices = np.asarray(chunk)
      if (indices.shape != (len(chunk), 2) or indices.dtype.kind not in 'iu'
          or np.any(indices < 0) or np.any(indices >= len(positions))):
        raise ValueError('Pairs must be in-range integer (candidate, reference) indices.')
      count = len(chunk)
      if count < self.batch_size:
        indices = np.concatenate((
            indices, np.repeat(indices[:1], self.batch_size - count, axis=0)))
      args = (
          positions[indices[:, 0]], positions[indices[:, 1]],
          atom_masks[indices[:, 0]], atom_masks[indices[:, 1]],
          np.arange(self.batch_size) < count)
      if self.batch_size == 1:
        args = tuple(value[0] for value in args)
      distance, valid = jax.device_get(self._compiled(*args))
      distances.append(np.atleast_1d(distance)[:count])
      validity.append(np.atleast_1d(valid)[:count])
      self.evaluated_pairs += count
    if not distances:
      return np.empty(0, np.float32), np.empty(0, bool)
    return np.concatenate(distances), np.concatenate(validity)


def newest_farthest_first(
    slot_ids, capacity: int,
    score_column: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
  """Select with d(candidate, selected), newest ties, invalid comparisons last.

  ``score_column(candidate_ids, reference_id)`` supplies directed distances and
  validity for an independent matrix oracle or the bounded real pair scorer.
  No N-by-N selection matrix is needed. Return stable admission-slot order.
  """
  ids = np.asarray(slot_ids, dtype=np.int64)
  if (ids.ndim != 1 or len(np.unique(ids)) != len(ids)
      or np.any(ids < 0) or capacity < 1):
    raise ValueError('Require unique nonnegative slot IDs and positive capacity.')
  ids = np.sort(ids)
  if len(ids) <= capacity:
    return ids
  selected = [int(ids[-1])]
  available = np.ones(len(ids), bool)
  available[-1] = False
  nearest = np.full(len(ids), np.inf)
  has_valid = np.zeros(len(ids), bool)
  while len(selected) < capacity:
    remaining = np.flatnonzero(available)
    distances, valid = score_column(ids[remaining], selected[-1])
    distances, valid = np.asarray(distances), np.asarray(valid, bool)
    if distances.shape != remaining.shape or valid.shape != remaining.shape:
      raise ValueError('score_column must return one distance/validity per candidate.')
    valid = valid & np.isfinite(distances) & (distances >= 0)
    nearest[remaining] = np.minimum(
        nearest[remaining], np.where(valid, distances, np.inf))
    has_valid[remaining] |= valid
    # Python tuple ordering makes newest-first ties and all-invalid fallback
    # explicit. Invalid candidates are not treated as infinitely far away.
    chosen = max(remaining, key=lambda i: (
        bool(has_valid[i]), nearest[i] if has_valid[i] else 0., int(ids[i])))
    selected.append(int(ids[chosen]))
    available[chosen] = False
  return np.sort(np.asarray(selected, np.int64))


def _positive_median(values):
  """Median of nonnegative finite values without overflowing an even sum."""
  values = np.sort(values)
  mid = len(values) // 2
  if len(values) % 2:
    return float(values[mid])
  return float(values[mid - 1]) * .5 + float(values[mid]) * .5


def _host_float(value):
  """Use float32 normally, retaining unusual but finite host option ranges."""
  return np.asarray(value, dtype=np.result_type(
      np.float32, np.min_scalar_type(value)))


def calibrate_radii(distances, valid, *, neighbors=5, radius_floor=.5):
  """Incoming d(i,j) nearest-neighbor medians, self excluded, duplicate zeros kept.

  Matrices are only needed for the capacity-bounded selected snapshot. Return
  (finite_radii [K], calibrated [K], valid_neighbor_counts [K]).
  """
  distances = np.asarray(distances)
  valid = np.asarray(valid, bool)
  if (distances.ndim != 2 or distances.shape[0] != distances.shape[1]
      or valid.shape != distances.shape):
    raise ValueError('Calibration requires equal square directed matrices.')
  if (isinstance(neighbors, (bool, np.bool_))
      or not isinstance(neighbors, (int, np.integer)) or neighbors < 1
      or np.ndim(radius_floor) or not np.isfinite(radius_floor)
      or radius_floor <= 0):
    raise ValueError('Require positive neighbors and a finite positive radius_floor.')
  valid = valid & np.isfinite(distances) & (distances >= 0)
  np.fill_diagonal(valid, False)
  counts = np.sum(valid, axis=0, dtype=np.int64)
  calibrated = counts >= neighbors
  radii = np.full(len(distances), radius_floor, np.result_type(
      distances.dtype, _host_float(radius_floor).dtype, np.float32))
  for reference in np.flatnonzero(calibrated):
    incoming = distances[valid[:, reference], reference]
    nearest = np.partition(incoming, neighbors - 1)[:neighbors]
    radii[reference] = max(_positive_median(nearest), radius_floor)
  return radii, calibrated, counts


@dataclasses.dataclass
class AdaptiveHistoryBank:
  """Admission-preserving wrapper; payloads are frozen until between-seed refresh.

  ``history`` retains ALL base-bank arrays for legacy CA admission checks.
  Use only ``payload()`` for adaptive forces. ``state_diagnostic`` returns a
  JSON-safe bank summary without scoring the full underlying history.
  """

  history: lr.LigandRepulsionBank
  options: Options
  _pair_scorer: DirectedPairScorer
  _snapshot_ids: np.ndarray = dataclasses.field(
      default_factory=lambda: np.empty(0, np.int64))
  _pending_ids: list[int] = dataclasses.field(default_factory=list)
  _radii: np.ndarray = dataclasses.field(
      default_factory=lambda: np.empty(0, np.float32))
  _calibrated: np.ndarray = dataclasses.field(
      default_factory=lambda: np.empty(0, bool))
  _ready: bool = False
  _snapshot_id: int = 0
  _last_refresh_completed: int | None = None
  _last_refresh_reason: str = 'no_history'
  _valid_pair_count: int = 0
  _possible_pair_count: int = 0

  @classmethod
  def create(cls, example, *, fold_input, ccd, metric, num_seeds, num_samples,
             fit_mask, options: Options, pocket_enabled=False,
             ligand_chain=None, max_symmetries=4096, softness=.1,
             source='reference', radius=6., falloff=4.):
    if not isinstance(options, Options):
      raise ValueError('options must be an adaptive Options instance.')
    if lr.canonical_metric(metric) != 'bisymrmsd':
      raise ValueError('Adaptive history requires bisymrmsd.')
    if not isinstance(pocket_enabled, (bool, np.bool_)):
      raise ValueError('pocket_enabled must be boolean.')
    bank_type = pr.PocketRepulsionBank if pocket_enabled else lr.LigandRepulsionBank
    kwargs = dict(
        fold_input=fold_input, ccd=ccd, metric='bisymrmsd', num_seeds=num_seeds,
        num_samples=num_samples, fit_mask=fit_mask, history_enabled=True,
        ligand_chain=ligand_chain, max_symmetries=max_symmetries, softness=softness)
    if pocket_enabled:
      kwargs.update(source=source, radius=radius, falloff=falloff)
    history = bank_type.create(example, **kwargs)
    return cls(history, options, DirectedPairScorer(
        history.context, options.pair_batch_size, softness))

  @property
  def diagnostics(self):
    return self.history.diagnostics

  def validate_layout(self, example):
    return self.history.validate_layout(example)

  def _score_column(self, candidates, reference):
    return self._pair_scorer.score_pairs(
        self.history.positions, self.history.atom_mask,
        ((int(candidate), int(reference)) for candidate in candidates))

  def add_seed(self, result, history_plddt_mask, seed=None):
    """Delegate admission verbatim, then refresh only from completed past seeds."""
    before = self.history.active.copy()
    self.history.add_seed(result, history_plddt_mask, seed=seed)
    admitted = np.flatnonzero(self.history.active & ~before)
    self._pending_ids.extend(int(slot) for slot in admitted)
    completed = self.history._next_seed
    if not self._ready:
      if np.count_nonzero(self.history.active) >= self.options.warmup:
        self._refresh(seed, 'warmup_threshold')
      else:
        self._last_refresh_reason = (
            'below_warmup' if np.any(self.history.active) else 'no_history')
    elif not self._pending_ids:
      self._last_refresh_reason = 'no_new_admissions'
    elif completed - self._last_refresh_completed >= self.options.refresh_seeds:
      self._refresh(seed, 'completed_seed_cadence')
    else:
      self._last_refresh_reason = 'cadence_pending'

  def _refresh(self, seed, reason):
    pool = np.union1d(self._snapshot_ids, self._pending_ids).astype(np.int64)
    selected = newest_farthest_first(
        pool, self.options.capacity, self._score_column)
    size = len(selected)
    distances = np.zeros((size, size), np.float32)
    valid = np.zeros((size, size), bool)
    # Coordinates are gathered by the scorer in bounded batches, not [K,K,T,A,3].
    # Only distance/valid matrices for the capped snapshot survive calibration.
    for column, reference in enumerate(selected):
      rows = np.flatnonzero(selected != reference)
      distances[rows, column], valid[rows, column] = self._score_column(
          selected[rows], reference)
    radii, calibrated, counts = calibrate_radii(
        distances, valid, neighbors=self.options.neighbors,
        radius_floor=self.options.radius_floor)
    self._snapshot_ids = selected
    self._radii, self._calibrated = radii, calibrated
    self._ready = True
    self._snapshot_id += 1
    self._last_refresh_completed = self.history._next_seed
    self._last_refresh_reason = reason
    self._valid_pair_count = int(valid.sum())
    self._possible_pair_count = size * (size - 1)
    pending_count = len(self._pending_ids)
    self._pending_ids.clear()
    self.diagnostics.append({
        **self.state_diagnostic(seed, 'snapshot_refresh'),
        'event': 'adaptive_history_refresh', 'pool_size': int(len(pool)),
        'pending_admissions': pending_count,
        'excluded_ids': [int(slot) for slot in np.setdiff1d(pool, selected)],
        'valid_incoming_counts': [int(count) for count in counts]})

  def payload(self):
    """Return a fixed-capacity NumPy array pytree; safe before any admission."""
    ids = (self._snapshot_ids if self._ready else
           np.flatnonzero(self.history.active))
    capacity = self.options.capacity
    size = len(ids)
    history = self.history
    positions = np.zeros((capacity, *history.positions.shape[1:]), np.float32)
    atom_mask = np.zeros((capacity, *history.atom_mask.shape[1:]), bool)
    residue_mask = np.zeros((capacity, history.residue_mask.shape[1]), bool)
    weights = np.zeros_like(residue_mask, np.float32)
    positions[:size] = history.positions[ids]
    atom_mask[:size] = history.atom_mask[ids]
    residue_mask[:size] = history.residue_mask[ids]
    reference_weights = getattr(history, 'reference_weights', None)
    if reference_weights is not None:
      weights[:size] = reference_weights[ids]
    radius_dtype = (self._radii.dtype if self._ready else
                    _host_float(self.options.radius_floor).dtype)
    radii = np.full(capacity, self.options.radius_floor, radius_dtype)
    calibrated = np.zeros(capacity, bool)
    if self._ready:
      radii[:size], calibrated[:size] = self._radii, self._calibrated
    return dict(
        positions=positions, active=np.arange(capacity) < size,
        atom_mask=atom_mask, residue_mask=residue_mask,
        context={key: np.array(value, copy=True)
                 for key, value in history.context.items()},
        reference_weights=weights, radii=radii, calibrated=calibrated,
        ready=np.asarray(self._ready, bool),
        near_ratio=_host_float(self.options.near_ratio),
        far_ratio=_host_float(self.options.far_ratio))

  def state_diagnostic(self, seed, phase):
    """Summarize cached host-bank state; never trigger comparisons or admission."""
    ids = (self._snapshot_ids if self._ready else
           np.flatnonzero(self.history.active))
    radii = self._radii[self._calibrated]
    record = dict(
        event='adaptive_history_state', phase=str(phase), ready=bool(self._ready),
        completed_seeds=int(self.history._next_seed),
        admitted_count=int(np.count_nonzero(self.history.active)),
        capacity=self.options.capacity, warmup=self.options.warmup,
        neighbors=self.options.neighbors, radius_floor=self.options.radius_floor,
        near_ratio=self.options.near_ratio, far_ratio=self.options.far_ratio,
        pair_batch_size=self.options.pair_batch_size,
        snapshot_id=self._snapshot_id, snapshot_ids=[int(slot) for slot in ids],
        snapshot_names=[self.history.names[slot] for slot in ids],
        snapshot_radii=([float(value) for value in self._radii]
                        if self._ready else [None] * len(ids)),
        snapshot_calibrated=(self._calibrated.tolist() if self._ready
                             else [False] * len(ids)),
        snapshot_size=int(len(ids)), pending_count=len(self._pending_ids),
        refresh_seeds=self.options.refresh_seeds,
        last_refresh_completed=self._last_refresh_completed,
        refresh_reason=self._last_refresh_reason,
        calibrated_count=int(np.count_nonzero(self._calibrated)),
        valid_pair_count=self._valid_pair_count,
        possible_pair_count=self._possible_pair_count,
        valid_pair_fraction=(self._valid_pair_count / self._possible_pair_count
                             if self._possible_pair_count else None),
        radius_min=float(radii.min()) if len(radii) else None,
        radius_median=_positive_median(radii) if len(radii) else None,
        radius_max=float(radii.max()) if len(radii) else None,
        evaluated_pairs=int(self._pair_scorer.evaluated_pairs),
        controller_metric='standard_directed_bisymrmsd',
        force_route=('pocket' if isinstance(self.history, pr.PocketRepulsionBank)
                     else 'global'))
    if seed is not None:
      record['seed'] = int(seed)
    return record
