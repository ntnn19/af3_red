# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0.
"""Metadata-only, annotation-only geometry reports, independent of clustering.

No structure, feature, context, coordinate or numeric-array payload is accepted.
The evaluator's detached JSON records are retained, not recomputed or ranked.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import re


_LABELS = ('no_flag', 'flagged', 'unassessed')
_CHECK_NAMES = (
    'finite_coordinates', 'bond_lengths', 'bonded_angles', 'protein_overlaps')
_METADATA = {
    'run_id', 'seed', 'sample', 'bias_weight', 'bias_sigma', 'structure_path',
    'ranking_score',
}
_FORBIDDEN = {
    'array', 'arrays', 'vector', 'vectors', 'embedding', 'embeddings',
    'matrix', 'matrices', 'distance_matrix', 'distances', 'feature', 'features',
    'coordinate', 'coordinates', 'coords', 'positions', 'ref_pos', 'ref_mask',
    'ref_space_uid', 'structure', 'context', 'code', 'script',
}
_ASSESSMENT_FIELDS = {
    'label', 'reasons', 'assessment_complete', 'ligand_chain',
    'layout_signature', 'reference_geometry_valid', 'checks', 'provenance',
}
_MAXIMA = {
    'bond_lengths': 'max_relative_deviation',
    'bonded_angles': 'max_absolute_deviation_degrees',
    'protein_overlaps': 'max_overlap_angstrom',
}
_CHECK_FIELDS = {
    'finite_coordinates': {
        'ligand_nonfinite_atom_count', 'protein_nonfinite_atom_count',
        'selected_ligand_heavy_atom_count', 'protein_heavy_atom_count'},
    'bond_lengths': {
        'max_relative_deviation', 'tolerance_relative',
        'invalid_reference_count', 'invalid_predicted_count'},
    'bonded_angles': {
        'max_absolute_deviation_degrees', 'tolerance_degrees',
        'invalid_reference_count', 'invalid_predicted_count'},
    'protein_overlaps': {
        'clash_scale', 'selected_ligand_heavy_atom_count',
        'protein_heavy_atom_count', 'unknown_radius_atom_count',
        'min_distance_angstrom', 'max_overlap_angstrom'},
}


def _key(key):
  if not isinstance(key, str) or not key or key.startswith('_'):
    raise ValueError(f'Invalid/private metadata field {key!r}.')
  normalized = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', key).lower()
  words = set(re.split(r'[^a-z0-9]+', normalized))
  # This is the one evaluator check whose name contains "coordinates".
  if (key != 'finite_coordinates'
      and (normalized in _FORBIDDEN or words & _FORBIDDEN)):
    raise ValueError(f'Forbidden array/feature metadata field {key!r}.')


def _scalar(value, where):
  # Exact types deliberately reject numpy scalars, arrays and custom objects.
  if value is None or type(value) in (str, bool, int):
    return value
  if type(value) is float and math.isfinite(value):
    return value
  raise ValueError(f'{where} must be a finite JSON scalar, not an array/object.')


def _json_metadata(value, where, *, _active=None, _depth=0):
  if _depth > 32:
    raise ValueError(f'{where}: metadata nesting exceeds 32 levels.')
  if type(value) is dict:
    active = set() if _active is None else _active
    if id(value) in active:
      raise ValueError(f'{where}: cyclic metadata is not JSON.')
    active.add(id(value))
    result = {}
    try:
      for key, item in value.items():
        _key(key)
        result[key] = _json_metadata(
            item, f'{where}.{key}', _active=active, _depth=_depth + 1)
    finally:
      active.remove(id(value))
    return result
  if type(value) is list:
    # Only declarative labels/reasons, never numeric vectors (even empty ones
    # are accepted only as string-list metadata, never under forbidden keys).
    if any(type(item) is not str for item in value):
      raise ValueError(f'{where} only permits lists of strings, not arrays.')
    return list(value)
  return _scalar(value, where)


def _nonempty(value, name):
  if type(value) is not str or not value.strip() or '\x00' in value:
    raise ValueError(f'{name} must be a nonempty string.')
  return value


def _reasons(value, where):
  if type(value) is not list or any(
      type(reason) is not str or not reason.strip() for reason in value):
    raise ValueError(f'{where} must be a list of nonempty reason strings.')


def _count(value, name, *, nullable=False):
  if nullable and value is None:
    return
  if type(value) is not int or value < 0:
    raise ValueError(f'{name} must be a nonnegative JSON integer.')


def _assessment(value):
  if type(value) is not dict or not _ASSESSMENT_FIELDS <= value.keys():
    raise ValueError('Assessment is missing required evaluator fields.')
  clean = _json_metadata(value, 'assessment')
  if clean['label'] not in _LABELS:
    raise ValueError('Invalid geometry quality label.')
  if (type(clean['assessment_complete']) is not bool
      or type(clean['reference_geometry_valid']) is not bool
      or type(clean['ligand_chain']) is not str
      or type(clean['layout_signature']) is not str):
    raise ValueError('Invalid evaluator completeness, reference or identity fields.')
  _reasons(clean['reasons'], 'assessment.reasons')
  checks = clean['checks']
  if type(checks) is not dict or not set(_CHECK_NAMES) <= checks.keys():
    raise ValueError('Assessment requires all geometry checks.')
  for name, check in checks.items():
    if type(check) is not dict:
      raise ValueError(f'Check {name!r} must be an object.')
    required = {'status', 'assessment_complete', 'reasons', 'expected_count',
                'assessed_count', 'flagged_count'}
    required |= _CHECK_FIELDS.get(name, set())
    if not required <= check.keys():
      raise ValueError(f'Check {name!r} is missing coverage/status fields.')
    if (check['status'] not in ('pass', 'flagged', 'unassessed', 'not_applicable')
        or type(check['assessment_complete']) is not bool):
      raise ValueError(f'Invalid check status/completeness in {name!r}.')
    _reasons(check['reasons'], f'{name}.reasons')
    for field in ('expected_count', 'assessed_count', 'flagged_count'):
      _count(check[field], f'{name}.{field}', nullable=field == 'expected_count')
    for field, item in check.items():
      if field != 'reasons':
        _scalar(item, f'{name}.{field}')
      if field.endswith('_count'):
        _count(item, f'{name}.{field}', nullable=True)
      elif field in _CHECK_FIELDS.get(name, ()) and item is not None:
        if type(item) not in (int, float) or item < 0:
          raise ValueError(f'{name}.{field} must be a nonnegative number or None.')
    expected = check['expected_count']
    if expected is not None and (
        check['assessed_count'] > expected or check['flagged_count'] > expected):
      raise ValueError(f'Check {name!r} coverage exceeds its expected count.')
    complete = check['assessment_complete']
    status = ('flagged' if check['flagged_count'] else
              'not_applicable' if complete and expected == 0 else
              'pass' if complete else 'unassessed')
    if (check['status'] != status
        or (complete and (expected is None
                          or check['assessed_count'] != expected))):
      raise ValueError(f'Inconsistent check status/coverage in {name!r}.')
  complete = all(check['assessment_complete'] for check in checks.values())
  label = ('flagged' if any(c['status'] == 'flagged' for c in checks.values())
           else 'no_flag' if complete else 'unassessed')
  if clean['label'] != label or clean['assessment_complete'] != complete:
    raise ValueError('Assessment label/completeness disagrees with its checks.')
  if label == 'no_flag' and not clean['reference_geometry_valid']:
    raise ValueError('A no_flag assessment requires valid reference geometry.')
  if label != 'no_flag' and not clean['reasons']:
    raise ValueError('Flagged/unassessed evaluations require reason strings.')
  if not set(r for c in checks.values() for r in c['reasons']) <= set(clean['reasons']):
    raise ValueError('Assessment reasons must retain all check reasons.')
  provenance = clean['provenance']
  if (type(provenance) is not dict or type(provenance.get('thresholds')) is not dict
      or type(provenance.get('evaluator')) is not str
      or not provenance['evaluator'].strip()
      or type(provenance.get('schema_version')) is not int
      or provenance['schema_version'] < 1
      or type(provenance.get('reference_source')) is not str):
    raise ValueError('Assessment requires evaluator/threshold/reference provenance.')
  # Extensions may add safe scalar fields, but cannot smuggle nested payloads
  # into the evaluator's top-level record.
  for field in clean.keys() - _ASSESSMENT_FIELDS:
    if (field in _METADATA | {'model_id', 'cluster_id', 'status', 'cluster_size'}
        or field.startswith('geometry_quality_')):
      raise ValueError(f'Reserved assessment field {field!r}.')
    _scalar(clean[field], f'assessment.{field}')
  return clean


def _annotation(assessment):
  result = dict(
      geometry_quality_label=assessment['label'],
      geometry_quality_complete=assessment['assessment_complete'],
      geometry_quality_reasons=';'.join(assessment['reasons']),
      geometry_quality_report='geometry_quality.json')
  for name, check in assessment['checks'].items():
    result[f'geometry_quality_{name}_flagged_count'] = check['flagged_count']
    if name in _MAXIMA and _MAXIMA[name] in check:
      result[f'geometry_quality_{name}_{_MAXIMA[name]}'] = check[_MAXIMA[name]]
  return result


def _relative(path, folder):
  return os.path.relpath(path, folder)


class ReportCollector:
  """Collect final-model annotations without controlling model admission.

  Relative query/structure paths are captured against the current directory
  at construction/add, then emitted relative to the report directory.
  ``options`` is None, a JSON dictionary or an evaluator Options instance.
  No files, structures or feature arrays are read, scored or retained.
  """

  def __init__(self, target_name, query_input_json, options=None):
    from alphafold3.model import geometry_quality  # pylint: disable=import-outside-toplevel

    self.target_name = _nonempty(target_name, 'target_name')
    if isinstance(query_input_json, Path):
      query_input_json = str(query_input_json)
    _nonempty(query_input_json, 'query_input_json')
    self.query_input_json = str(Path(query_input_json).expanduser().resolve())
    if options is None:
      options = {}
    elif isinstance(options, geometry_quality.Options):
      options = options.as_dict()
    if type(options) is not dict:
      raise ValueError('options must be a JSON dictionary or Options.')
    clean_options = _json_metadata(options, 'options')
    try:
      self.options = geometry_quality.Options(**clean_options).as_dict()
    except TypeError as exc:
      raise ValueError(f'Invalid geometry quality options: {exc}') from exc
    self._records = {}

  def add(self, model_id, assessment, **metadata):
    """Retain a deep copy; return only flat scalar cluster metadata.

    IDs must be unique. Supported metadata: run_id, seed, sample, bias_weight,
    bias_sigma, structure_path, ranking_score. No cluster IDs/status may be
    supplied or changed here. A rejected addition does not reserve its ID.
    """
    _nonempty(model_id, 'model_id')
    if model_id in self._records:
      raise ValueError(f'Duplicate model_id {model_id!r}.')
    clean = {}
    for key, item in metadata.items():
      if key not in _METADATA:
        _key(key)
        raise ValueError(f'Forbidden/reserved model metadata field {key!r}.')
      clean[key] = _scalar(item, key)
      if item is None:
        continue
      if key in ('run_id', 'structure_path'):
        _nonempty(item, key)
      elif key in ('seed', 'sample'):
        _count(item, key)
      elif type(item) not in (float, int):
        raise ValueError(f'{key} must be a finite JSON number or None.')
      if key == 'structure_path':
        clean[key] = str(Path(item).expanduser().resolve())
    result = _assessment(assessment)
    annotation = _annotation(result)
    self._records[model_id] = dict(model_id=model_id, **clean, **result)
    return annotation

  def write(self, output_dir, status='complete'):
    """Write geometry_quality.csv/json independently of clustering success.

    ``status`` is exactly 'partial' or 'complete': sweep progress, not check
    coverage. May be called after every sweep point and again after completion.
    Returns ``{'quality_csv': Path, 'quality_json': Path, 'report': dict}``.
    Every returned report is detached; writes never freeze the collector.
    """
    if type(status) is not str or status not in ('partial', 'complete'):
      raise ValueError("status must be 'partial' or 'complete'.")
    folder = Path(output_dir).expanduser().resolve()
    records = [copy.deepcopy(self._records[key]) for key in sorted(self._records)]
    for record in records:
      if record.get('structure_path'):
        record['structure_path'] = _relative(record['structure_path'], folder)
    report = dict(
        schema_version=1, annotation_only=True, status=status,
        target_name=self.target_name,
        query_input_json=_relative(self.query_input_json, folder),
        options=copy.deepcopy(self.options), models=records,
        summary=dict(
            model_count=len(records),
            label_counts={label: sum(r['label'] == label for r in records)
                          for label in _LABELS},
            assessment_complete_count=sum(r['assessment_complete'] for r in records),
            assessment_incomplete_count=sum(not r['assessment_complete'] for r in records)))
    rows = []
    for record in records:
      row = {key: record[key] for key in ('model_id', *_METADATA) if key in record}
      row.update(_annotation(record))
      for name, check in record['checks'].items():
        for field, item in check.items():
          row[f'geometry_quality_{name}_{field}'] = (
              ';'.join(item) if field == 'reasons' else item)
      rows.append(row)
    fields = ['model_id', 'run_id', 'seed', 'sample', 'bias_weight', 'bias_sigma',
              'structure_path', 'ranking_score', 'geometry_quality_label',
              'geometry_quality_complete', 'geometry_quality_reasons',
              'geometry_quality_report']
    fields += sorted({key for row in rows for key in row} - set(fields))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
    csv_path, json_path = folder/'geometry_quality.csv', folder/'geometry_quality.json'
    # Protect source inputs, including symlink and existing hard-link aliases.
    protected = [Path(self.query_input_json)]
    protected.extend(Path(r['structure_path']) for r in self._records.values()
                     if r.get('structure_path'))
    for destination in (csv_path, json_path):
      if any(destination.resolve() == path.resolve() or (
          destination.exists() and path.exists() and destination.samefile(path))
             for path in protected):
        raise ValueError('Geometry reports must not overwrite query/structure inputs.')
    if csv_path.resolve() == json_path.resolve() or (
        csv_path.exists() and json_path.exists() and csv_path.samefile(json_path)):
      raise ValueError('Geometry report outputs must not alias one another.')
    folder.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(stream.getvalue(), encoding='utf-8')
    json_path.write_text(text, encoding='utf-8')
    return dict(quality_csv=csv_path, quality_json=json_path, report=report)
