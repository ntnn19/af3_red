"""Deterministic host-only clustering of compact, already pooled features.

No learned features, distances, or intermediate arrays are exported.  This
module deliberately imports neither JAX nor scikit-learn.  Average linkage is
weighted by original model multiplicity, including exact duplicate vectors.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


_RESERVED = {'model_id', 'cluster_id', 'status', 'reason', 'cluster_size'}
_FORBIDDEN = {
    'vector', 'vectors', 'embedding', 'embeddings', 'raw_embeddings',
    'distance_matrix', 'distances', 'features', 'code', 'script',
}
# Absolute tolerance on the bounded [0, 2] cosine-distance scale: about 7e-15.
# This small float64 roundoff allowance is not a feature-similarity threshold.
# Weighted medoid sums use this allowance per original model. Always anchor
# ties to the true minimum, not the last lexical candidate (no chained ties).
_COSINE_ROUNDOFF_ATOL = 32 * np.finfo(np.float64).eps


def _safe_json(value, *, where='metadata', scalar_only=False):
  """Copy declarative metadata, never accepting an ndarray or private field."""
  if isinstance(value, np.generic):
    value = value.item()
  if isinstance(value, Path):
    return str(value)
  if value is None or isinstance(value, (str, bool, int)):
    return value
  if isinstance(value, float):
    if not math.isfinite(value):
      raise ValueError(f'{where} must be finite.')
    return value
  if not scalar_only and isinstance(value, dict):
    result = {}
    for key, item in value.items():
      if (not isinstance(key, str) or key.startswith('_')
          or key.lower() in _FORBIDDEN):
        raise ValueError(f'{where}: forbidden/private metadata field {key!r}.')
      result[key] = _safe_json(item, where=f'{where}.{key}')
    return result
  if not scalar_only and isinstance(value, (list, tuple)):
    # Descriptive provenance labels are useful; numeric sequences could be
    # embeddings and are not part of this metadata API.
    if not all(isinstance(item, str) for item in value):
      raise ValueError(f'{where}: only string lists are allowed in provenance.')
    return list(value)
  raise ValueError(f'{where} must contain declarative JSON metadata, not arrays.')


def _path_reference(value, folder):
  """Return a portable relative file reference on the same filesystem."""
  source = Path(value).expanduser().resolve()
  try:
    return os.path.relpath(source, folder)
  except ValueError:  # e.g. different Windows volumes
    return str(source)


class InMemoryClusters:
  """Collect CPU feature copies and cluster once all target models finish.

  ``max_memory_bytes`` caps a conservative array-workspace estimate *before*
  allocating the quadratic matrix.  It is not a process-RSS guarantee: Python
  metadata, allocator and BLAS overhead are reported as excluded.  Feature
  storage itself is also budget-checked on add.  Runtime is O(U**3 + U**2*D)
  for U distinct vectors, with O(U**2 + N*D) array memory.
  """

  def __init__(
      self, k, *, target_name, query_input_json, ligand_chain,
      feature_provenance=None, max_memory_bytes=256 * 1024 * 1024,
  ):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
      raise ValueError('k must be an explicit positive integer.')
    if (isinstance(max_memory_bytes, bool)
        or not isinstance(max_memory_bytes, (int, np.integer))
        or max_memory_bytes < 1):
      raise ValueError('max_memory_bytes must be a positive integer.')
    for name, value in (('target_name', target_name),
                        ('query_input_json', query_input_json),
                        ('ligand_chain', ligand_chain)):
      if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f'{name} must be nonempty.')
    self.k = int(k)
    self.target_name = str(target_name)
    self.query_input_json = str(Path(query_input_json).expanduser().resolve())
    self.ligand_chain = str(ligand_chain)
    self.feature_provenance = _safe_json(feature_provenance or {})
    self.max_memory_bytes = int(max_memory_bytes)
    self._records = {}
    self._vectors = {}
    self._dimension = None

  def add(self, model_id, vector, *, valid=True, reason=None, **metadata):
    """Store a detached float64 CPU copy, or an explicitly unclustered row.

    Malformed dimensions and duplicate IDs are programmer errors.  Missing,
    nonfinite and zero-norm features are retained with explicit invalid reasons.
    A caller's ``valid=False`` reason takes precedence over feature inspection.
    Relative structure paths are resolved against the working directory now,
    not against a potentially different working directory when writing.
    """
    if not isinstance(model_id, str) or not model_id.strip():
      raise ValueError('model_id must be a nonempty string.')
    if model_id in self._records:
      raise ValueError(f'Duplicate model_id {model_id!r}.')
    if not isinstance(valid, (bool, np.bool_)):
      raise ValueError('valid must be boolean.')
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
      raise ValueError('reason must be a nonempty string or None.')
    clean = {}
    for key, value in metadata.items():
      if key in _RESERVED or key.startswith('_') or key.lower() in _FORBIDDEN:
        raise ValueError(f'Forbidden/reserved model metadata field {key!r}.')
      clean[key] = _safe_json(value, where=key, scalar_only=True)
      if (key == 'structure_path' and isinstance(clean[key], str)
          and clean[key]):
        clean[key] = str(Path(clean[key]).expanduser().resolve())
    array = None
    if vector is not None:
      raw = np.asarray(vector)
      if raw.ndim != 1 or raw.size == 0:
        raise ValueError('Feature vector must have nonempty one-dimensional shape.')
      if raw.dtype.kind not in 'fiu':
        raise ValueError('Feature vector must have a real numeric dtype.')
      if self._dimension is not None and raw.size != self._dimension:
        raise ValueError(
            f'Feature dimension {raw.size} does not match {self._dimension}.')
      array = np.array(raw, dtype=np.float64, copy=True)
    invalid = reason if not valid else None
    if not valid:
      invalid = invalid or 'invalid_feature'
    elif array is None:
      invalid = 'missing_feature'
    elif not np.isfinite(array).all():
      invalid = 'nonfinite_feature'
    elif not np.any(array):
      invalid = 'zero_norm_feature'
    if invalid is None:
      # Reserve space for the owned feature and normalization scratch.
      projected = sum(v.nbytes for v in self._vectors.values()) + array.nbytes
      if 2 * projected > self.max_memory_bytes:
        raise MemoryError('Clustering feature storage exceeds max_memory_bytes; '
                          'ordinary model outputs are not changed.')
      array[array == 0] = 0  # Canonicalize signed zero for duplicate grouping.
      self._vectors[model_id] = array
    if array is not None and self._dimension is None:
      self._dimension = int(array.size)
    self._records[model_id] = dict(
        model_id=model_id, **clean, cluster_id=None, status='unclustered',
        reason=invalid)

  def cluster(self):
    """Return a fresh JSON-safe report; never include feature values."""
    ids = sorted(self._vectors)
    if self.k > len(ids):
      raise ValueError(f'k={self.k} exceeds valid model count {len(ids)}.')
    # Float64 byte identity is intentional, not tolerance-based quantisation.
    duplicates = {}
    for model_id in ids:
      duplicates.setdefault(self._vectors[model_id].tobytes(), []).append(model_id)
    groups = sorted(duplicates.values(), key=lambda group: group[0])
    u, n, d = len(groups), len(ids), self._dimension or 0
    if self.k > u:
      raise ValueError(f'k={self.k} exceeds distinct valid vector count {u}; '
                       'exact duplicate features must remain together.')
    feature_bytes = sum(v.nbytes for v in self._vectors.values())
    # Owned vectors + keys (full byte copies), normalized rows, matrix and
    # conservative matrix/BLAS scratch plus linear linkage/medoid workspace.
    estimate = 2 * feature_bytes + 16 * u * u + 32 * u * d + 128 * (n + u)
    if estimate > self.max_memory_bytes:
      raise MemoryError(
          f'Clustering estimated array workspace {estimate} bytes exceeds '
          f'max_memory_bytes={self.max_memory_bytes}; {n} valid models, '
          f'{u} distinct vectors. Ordinary model outputs are not changed.')
    normalized = np.stack([self._vectors[group[0]] for group in groups])
    # Scaled normalization avoids overflow/underflow for finite large/tiny data.
    normalized /= np.max(np.abs(normalized), axis=1, keepdims=True)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    distances = normalized @ normalized.T
    distances *= -1
    distances += 1
    np.clip(distances, 0, 2, out=distances)
    # Only upper triangle is active; smallest fixed slot is smallest model ID
    # of each cluster. Row-major traversal implements lexical tie breaks.
    for row in range(u):
      distances[row, :row + 1] = np.inf
    members = {i: [i] for i in range(u)}
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    while len(members) > self.k:
      minimum = float(np.min(distances))
      if not math.isfinite(minimum):
        raise RuntimeError('No finite linkage candidate.')
      # Scan rows to avoid allocating a second quadratic matrix or mask.
      # Insertion order of the remaining fixed slots is lexical.
      for left in members:
        tied = np.flatnonzero(
            distances[left, left + 1:] <= minimum + _COSINE_ROUNDOFF_ATOL)
        if tied.size:
          right = left + 1 + int(tied[0])
          break
      total = int(sizes[left] + sizes[right])
      for other in members:
        if other in (left, right):
          continue
        li, lj = sorted((int(left), other))
        ri, rj = sorted((int(right), other))
        merged = ((sizes[left] * distances[li, lj]
                   + sizes[right] * distances[ri, rj]) / total)
        distances[li, lj] = merged
      sizes[left] = total
      sizes[right] = 0
      members[left].extend(members.pop(right))
      distances[right, :] = np.inf
      distances[:, right] = np.inf
    models = {i: copy.deepcopy(self._records[i]) for i in sorted(self._records)}
    representatives = []
    multiplicities = np.array([len(group) for group in groups])
    for cluster_id, indices in enumerate(members.values()):
      indices = sorted(indices)
      # Distance to every *original* model, not centroid distance; duplicate
      # multiplicities participate in the medoid just as in average linkage.
      cluster_size = sum(len(groups[i]) for i in indices)
      weights = multiplicities[indices]
      objectives = np.empty(len(indices), dtype=np.float64)
      for position, index in enumerate(indices):
        scores = normalized[indices] @ normalized[index]
        scores *= -1
        scores += 1
        np.clip(scores, 0, 2, out=scores)
        scores[position] = 0
        objectives[position] = float(scores @ weights)
      # Comparing sums with N times the tolerance is equivalent to comparing
      # mean distances; duplicating every model must not alter the tie policy.
      best = indices[int(np.flatnonzero(
          objectives <= objectives.min() + cluster_size * _COSINE_ROUNDOFF_ATOL
      )[0])]
      for index in indices:
        for model_id in groups[index]:
          models[model_id].update(cluster_id=cluster_id, status='clustered',
                                  reason=None)
      representative = copy.deepcopy(models[groups[best][0]])
      representative['cluster_size'] = cluster_size
      representatives.append(representative)
    return dict(
        schema_version=1, target_name=self.target_name,
        query_input_json=self.query_input_json, ligand_chain=self.ligand_chain,
        feature_provenance=copy.deepcopy(self.feature_provenance),
        models=list(models.values()), representatives=representatives,
        summary=dict(
            requested_k=self.k, cluster_count=len(representatives),
            model_count=len(models), valid_count=n, unclustered_count=len(models)-n,
            distinct_valid_count=u, feature_dimension=d,
            algorithm='average_linkage', metric='cosine',
            duplicate_policy='exact_vectors_together_with_multiplicity',
            representative_policy='actual_medoid_then_lexical_model_id',
            memory=dict(feature_bytes=feature_bytes,
                        estimated_peak_array_bytes=estimate,
                        max_memory_bytes=self.max_memory_bytes,
                        excludes='Python metadata, allocator and BLAS overhead'),
        ),
    )

  def write(self, output_dir):
    """Write only the two documented files; return paths and their report.

    Return keys are ``memberships_csv``, ``representatives_json``, ``report``.
    All model records (not just medoids) are retained in the JSON so selection
    by explicit model ID remains possible. Paths are relative to its folder.
    """
    report = self.cluster()  # Fail before creating any files.
    folder = Path(output_dir).expanduser().resolve()
    report['query_input_json'] = _path_reference(self.query_input_json, folder)
    for record in report['models'] + report['representatives']:
      if record.get('structure_path'):
        record['structure_path'] = _path_reference(record['structure_path'], folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / 'cluster_memberships.csv'
    json_path = folder / 'cluster_representatives.json'
    fields = ['model_id', 'cluster_id', 'status', 'reason']
    fields += sorted({key for row in report['models'] for key in row} - set(fields))
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
      writer = csv.DictWriter(handle, fieldnames=fields)
      writer.writeheader()
      writer.writerows(report['models'])
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n',
        encoding='utf-8')
    return dict(memberships_csv=csv_path, representatives_json=json_path,
                report=report)
