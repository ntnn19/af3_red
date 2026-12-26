# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0.
"""Host-only, annotation-only checks of one ligand's final coordinates.

The reference is the *prepared* ``ref_pos`` conformer, not a crystal structure.
These engineering limits are not calibrated measures of pose correctness.
There is deliberately no torsion, RMSD, energy, ranking or admission logic here.

Only NumPy is imported eagerly. CCD connectivity is read directly; SMILES uses
RDKit lazily, with the same element-counter graph-order names as AF3's
``assign_atom_names_from_graph`` / ``ligand_references._smiles_graph``. No bond
is ever inferred from coordinates. H, D, T and masked/padded atoms are ignored.
Contexts contain private reference arrays; results contain no coordinates.

Comparisons are strict, with a small float32 roundoff allowance at equality:
8 float32 eps for relative lengths/distances and its degree equivalent for
angles. Protein and ligand distance blocks are bounded in both dimensions.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import numbers

import numpy as np


_EPS = 8 * float(np.finfo(np.float32).eps)
_ANGLE_EPS = math.degrees(_EPS)
_HYDROGENS = frozenset(('H', 'D', 'T'))
# Conventional element-specific van der Waals radii (Angstrom). Unsupported
# elements are not assigned a guessed radius. This is not a force field.
_VDW = {
    'B': 1.92, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'F': 1.47,
    'SI': 2.10, 'P': 1.80, 'S': 1.80, 'CL': 1.75, 'SE': 1.90,
    'BR': 1.85, 'I': 1.98,
}
_METALS = frozenset(
    'LI BE NA MG AL K CA SC TI V CR MN FE CO NI CU ZN GA RB SR Y ZR NB MO '
    'TC RU RH PD AG CD IN SN CS BA LA CE PR ND PM SM EU GD TB DY HO ER TM '
    'YB LU HF TA W RE OS IR PT AU HG TL PB BI PO FR RA AC TH PA U NP PU '
    'AM CM BK CF ES FM MD NO LR RF DB SG BH HS MT DS RG CN NH FL MC LV'.split()
)
_CHECK_NAMES = ('finite_coordinates', 'bond_lengths', 'bonded_angles',
                'protein_overlaps')


@dataclasses.dataclass(frozen=True)
class Options:
  ligand_chain: str | None = None
  bond_relative_tolerance: float = .15
  angle_tolerance_degrees: float = 20.
  clash_scale: float = .75
  protein_block_size: int = 256

  def __post_init__(self):
    if self.ligand_chain is not None and (
        not isinstance(self.ligand_chain, str) or not self.ligand_chain.strip()):
      raise ValueError('ligand_chain must be a nonempty string or None')
    for name, upper, inclusive in (
        ('bond_relative_tolerance', 1., False),
        ('angle_tolerance_degrees', 180., False),
        ('clash_scale', 1., True),
    ):
      value = getattr(self, name)
      if (isinstance(value, (bool, np.bool_))
          or not isinstance(value, numbers.Real) or not math.isfinite(value)
          or value <= 0 or value > upper or (value == upper and not inclusive)):
        end = ']' if inclusive else ')'
        raise ValueError(f'{name} must be finite in (0, {upper}{end}')
      object.__setattr__(self, name, float(value))
    size = self.protein_block_size
    if (isinstance(size, (bool, np.bool_))
        or not isinstance(size, numbers.Integral) or not 1 <= size <= 4096):
      raise ValueError('protein_block_size must be an integer in [1, 4096]')
    object.__setattr__(self, 'protein_block_size', int(size))

  def as_dict(self):
    return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, eq=False)
class Context:
  ligand_chain: str
  layout_signature: str
  provenance: dict
  reference_geometry_valid: bool
  options: Options
  _shape: tuple
  _ligand_indices: np.ndarray
  _protein_indices: np.ndarray
  _ligand_radii: np.ndarray
  _protein_radii: np.ndarray
  _bonds: np.ndarray
  _angles: np.ndarray
  _bond_targets: np.ndarray
  _angle_targets: np.ndarray
  _chemistry_reason: str | None
  _reference_reasons: tuple
  _unsupported_reason: str | None


class _Unavailable(ValueError):
  def __init__(self, reason, *, unsupported=False):
    super().__init__(reason)
    self.reason = reason
    self.unsupported = unsupported


def _readonly(value, dtype=None):
  result = np.array(value, dtype=dtype, copy=True)
  result.setflags(write=False)
  return result


def _binary(value):
  array = np.asarray(value)
  if array.dtype.kind not in 'biuf' or not np.all(
      np.isfinite(array) & ((array == 0) | (array == 1))):
    raise ValueError('mask must contain only finite binary values')
  return array.astype(bool)


def _layout_arrays(example):
  """Read the same dense atom layout as ligand_references, without native deps."""
  try:
    layout = example['token_atoms_layout']
    if isinstance(layout, np.ndarray):
      layout = layout.item()
    mask = _binary(example['pred_dense_atom_mask'])
    protein = _binary(example['is_protein'])
    arrays = tuple(np.asarray(getattr(layout, name)) for name in (
        'chain_id', 'res_id', 'atom_name', 'atom_element'))
    if (mask.ndim != 2 or not all(mask.shape)
        or any(a.shape != mask.shape for a in arrays)
        or protein.shape != mask.shape[:1]):
      raise ValueError('layout arrays must have consistent nonempty [T,A] shape')
    return arrays, mask, protein
  except (KeyError, AttributeError, TypeError) as exc:
    raise ValueError('missing or invalid dense target atom layout') from exc


def _digest(value):
  return hashlib.sha256(json.dumps(
      value, sort_keys=True, separators=(',', ':'), allow_nan=False
  ).encode()).hexdigest()


def _layout_signature(arrays, mask, protein):
  return _digest({
      'shape': list(mask.shape), 'mask': mask.ravel().tolist(),
      'is_protein': protein.tolist(),
      'identities': [a.astype(str).ravel().tolist() for a in arrays],
  })


def _column(entry, name, *, required=True):
  value = entry.get(name)
  if value is None:
    if required:
      raise _Unavailable('missing_ccd_graph_columns')
    return []
  if isinstance(value, str):
    raise _Unavailable('invalid_ccd_graph_columns')
  try:
    return list(value)
  except TypeError as exc:
    raise _Unavailable('invalid_ccd_graph_columns') from exc


def _validate_graph(names, elements, bonds):
  if (not names or len(names) != len(set(names)) or any(not n for n in names)
      or len(names) != len(elements)
      or any(not e or e in _HYDROGENS for e in elements)):
    raise _Unavailable('invalid_declared_ligand_graph')
  if any(e in _METALS for e in elements):
    raise _Unavailable('unsupported_metal_ligand', unsupported=True)
  nonmetals = set(
      'B C N O F SI P S CL SE BR I HE NE AR KR XE RN OG GE AS SB TE AT TS'.split())
  if any(e not in nonmetals for e in elements):
    raise _Unavailable('invalid_declared_ligand_element')
  neighbors = [set() for _ in names]
  seen = set()
  for i, j in bonds:
    pair = tuple(sorted((i, j)))
    if i == j or pair in seen:
      raise _Unavailable('invalid_declared_ligand_bonds')
    seen.add(pair)
    neighbors[i].add(j)
    neighbors[j].add(i)
  visited, pending = set(), [0]
  while pending:
    i = pending.pop()
    if i not in visited:
      visited.add(i)
      pending.extend(neighbors[i] - visited)
  if len(visited) != len(names):
    raise _Unavailable('unsupported_disconnected_ligand', unsupported=True)
  angles = [(i, center, k) for center, near in enumerate(neighbors)
            for i, k in itertools.combinations(sorted(near), 2)]
  return (tuple(names), tuple(elements), sorted(seen), angles)


def _declared_graph(chain, ccd):
  smiles = getattr(chain, 'smiles', None)
  if smiles is not None:
    try:
      from rdkit import Chem  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
      raise _Unavailable('smiles_chemistry_dependency_unavailable') from exc
    try:
      mol = Chem.MolFromSmiles(smiles)
      if mol is None:
        raise _Unavailable('invalid_ligand_smiles')
      mol = Chem.AddHs(mol)
      if any(b.GetBondType() not in (
          Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE,
          Chem.BondType.AROMATIC, Chem.BondType.QUADRUPLE)
             for b in mol.GetBonds()):
        raise _Unavailable('unsupported_coordination_bond', unsupported=True)
      counts, names, elements, indices = collections.Counter(), [], [], {}
      for atom in mol.GetAtoms():
        symbol = atom.GetSymbol().upper()
        counts[symbol] += 1
        if atom.GetAtomicNum() > 1:
          indices[atom.GetIdx()] = len(names)
          names.append(f'{symbol}{counts[symbol]}')
          elements.append(symbol)
      bonds = [(indices[b.GetBeginAtomIdx()], indices[b.GetEndAtomIdx()])
               for b in mol.GetBonds()
               if b.GetBeginAtomIdx() in indices and b.GetEndAtomIdx() in indices]
    except (RuntimeError, TypeError, ValueError) as exc:
      if isinstance(exc, _Unavailable):
        raise
      raise _Unavailable('invalid_ligand_smiles') from exc
    return (*_validate_graph(names, elements, bonds), 'smiles')
  codes = getattr(chain, 'ccd_ids', None)
  if codes is None:
    raise _Unavailable('missing_ligand_chemistry')
  if isinstance(codes, str) or len(codes) != 1:
    raise _Unavailable('unsupported_multicomponent_ligand', unsupported=True)
  entry = ccd.get(codes[0]) if ccd is not None else None
  if entry is None:
    raise _Unavailable('missing_ccd_component')
  raw_names = [str(n) for n in _column(entry, '_chem_comp_atom.atom_id')]
  raw_elements = [str(e).upper() for e in _column(
      entry, '_chem_comp_atom.type_symbol')]
  if len(raw_names) != len(raw_elements) or len(set(raw_names)) != len(raw_names):
    raise _Unavailable('invalid_ccd_atom_columns')
  if any(e in _METALS for e in raw_elements):
    raise _Unavailable('unsupported_metal_ligand', unsupported=True)
  heavy = [(n, e) for n, e in zip(raw_names, raw_elements, strict=True)
           if e not in _HYDROGENS]
  names = [n for n, _ in heavy]
  elements = [e for _, e in heavy]
  indices = {n: i for i, n in enumerate(names)}
  left = _column(entry, '_chem_comp_bond.atom_id_1', required=len(names) > 1)
  right = _column(entry, '_chem_comp_bond.atom_id_2', required=len(names) > 1)
  orders = _column(entry, '_chem_comp_bond.value_order', required=False)
  if len(left) != len(right) or (orders and len(orders) != len(left)):
    raise _Unavailable('invalid_ccd_bond_columns')
  if any(str(v).upper().startswith(('DAT', 'COORD', 'METAL'))
         for v in orders):
    raise _Unavailable('unsupported_coordination_bond', unsupported=True)
  bonds = []
  for a, b in zip(left, right, strict=True):
    if a not in raw_names or b not in raw_names:
      raise _Unavailable('unknown_ccd_bond_atom')
    if a in indices and b in indices:
      bonds.append((indices[a], indices[b]))
  return (*_validate_graph(names, elements, bonds), 'ccd')


def _ligands(fold_input):
  for field in ('ligand_chains', 'ligands'):
    chains = getattr(fold_input, field, None)
    if chains:
      return list(chains)
  return [c for c in getattr(fold_input, 'chains', ())
          if hasattr(c, 'smiles') or hasattr(c, 'ccd_ids')]


def _angle_values(xyz, angles):
  if not len(angles):
    return np.empty(0, float)
  with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
    u = xyz[angles[:, 0]] - xyz[angles[:, 1]]
    v = xyz[angles[:, 2]] - xyz[angles[:, 1]]
    un = np.linalg.norm(u, axis=1)
    vn = np.linalg.norm(v, axis=1)
    # atan2 is stable near 0/180 and does not require cosine clipping.
    u = u / un[:, None]
    v = v / vn[:, None]
    sine = np.linalg.norm(np.cross(u, v), axis=1)
    cosine = np.sum(u * v, axis=1)
    result = np.degrees(np.arctan2(sine, cosine))
    # An angle needs two nonzero vectors, not a unique plane. In particular,
    # linear ligand chemistry has a well-defined 180-degree bonded angle.
    valid = (un > 0) & (vn > 0) & np.isfinite(un) & np.isfinite(vn) & np.isfinite(result)
  return np.where(valid, result, np.nan)


def _reference(example, shape, indices, bonds, angles):
  reasons = []
  targets_b = np.full(len(bonds), np.nan)
  targets_a = np.full(len(angles), np.nan)
  signature = None
  try:
    pos = np.asarray(example['ref_pos'], dtype=np.float64)
    mask = _binary(example['ref_mask'])
    uid = np.asarray(example['ref_space_uid'])
    if pos.shape != (*shape, 3) or mask.shape != shape or uid.shape != shape:
      raise ValueError('reference feature shape mismatch')
    coords = pos.reshape(-1, 3)[indices]
    selected_mask = mask.ravel()[indices]
    selected_uid = uid.ravel()[indices].astype(np.float64)
    # Hash the original reference values, not a float32/JSON coordinate export.
    hasher = hashlib.sha256()
    for array in (coords, selected_mask, selected_uid):
      hasher.update(np.ascontiguousarray(array).tobytes())
    signature = hasher.hexdigest()
    finite = np.isfinite(coords).all(axis=1)
    if not selected_mask.all():
      reasons.append('invalid_reference_mask')
    if not finite.all():
      reasons.append('nonfinite_reference_coordinates')
    space_valid = (len(selected_uid) > 0
                   and np.isfinite(selected_uid).all()
                   and (selected_uid >= 0).all()
                   and (selected_uid == np.floor(selected_uid)).all()
                   and (selected_uid == selected_uid[0]).all())
    if not space_valid:
      reasons.append('invalid_reference_space_uid')
    valid = finite & selected_mask & space_valid
    with np.errstate(over='ignore', invalid='ignore'):
      if len(bonds):
        lengths = np.linalg.norm(
            coords[bonds[:, 0]] - coords[bonds[:, 1]], axis=1)
        good = valid[bonds].all(axis=1) & np.isfinite(lengths) & (lengths > 0)
        targets_b[good] = lengths[good]
      if len(angles):
        values = _angle_values(coords, angles)
        good = valid[angles].all(axis=1) & np.isfinite(values)
        targets_a[good] = values[good]
    if not np.isfinite(targets_b).all():
      reasons.append('invalid_reference_bond_lengths')
    if not np.isfinite(targets_a).all():
      reasons.append('invalid_reference_bonded_angles')
  except (KeyError, TypeError, ValueError, OverflowError):
    reasons.append('missing_or_invalid_reference_features')
  return targets_b, targets_a, tuple(reasons), signature


def make_context(example, fold_input, ccd, options=Options()) -> Context:
  """Freeze one target's graph/reference. Reuse this object across predictions.

  Multiple input ligands require an explicit chain even if only one has usable
  chemistry. Wrong/ambiguous chain selection is a configuration error. Missing
  target features/chemistry instead produce an unassessed context.
  """
  if not isinstance(options, Options):
    raise TypeError('options must be Options')
  chains = _ligands(fold_input)
  ids = [str(c.id) for c in chains]
  if len(ids) != len(set(ids)):
    raise ValueError('duplicate input ligand chain IDs')
  if options.ligand_chain is not None:
    if options.ligand_chain not in ids:
      raise ValueError(f'Query ligand chain {options.ligand_chain!r} not found')
    chain = chains[ids.index(options.ligand_chain)]
  elif len(chains) > 1:
    raise ValueError('Multiple query ligands; set ligand_chain explicitly: '
                     + ', '.join(ids))
  else:
    chain = chains[0] if chains else None
  selected = str(chain.id) if chain is not None else ''
  shape, signature, source, reference_signature = (), '', None, None
  li, pi = np.empty(0, int), np.empty(0, int)
  lr, pr = np.empty(0), np.empty(0)
  bonds, angles = np.empty((0, 2), int), np.empty((0, 3), int)
  bt, at, ref_reasons = np.empty(0), np.empty(0), ()
  chemistry_reason, unsupported = None, None
  graph_signature = None
  try:
    arrays, mask, protein = _layout_arrays(example)
    signature = _layout_signature(arrays, mask, protein)
    shape = mask.shape
    chain_ids, residues, names, elements = arrays
    elements = np.char.upper(elements.astype(str))
    heavy = mask & ~np.isin(elements, list(_HYDROGENS))
    li = np.flatnonzero(heavy & (chain_ids == selected) & ~protein[:, None])
    pi = np.flatnonzero(heavy & protein[:, None])
    lr = np.array([_VDW.get(e, np.nan) for e in elements.ravel()[li]])
    pr = np.array([_VDW.get(e, np.nan) for e in elements.ravel()[pi]])
    if chain is None:
      raise _Unavailable('no_query_ligand', unsupported=True)
    if any(e in _METALS for e in elements.ravel()[li]):
      raise _Unavailable('unsupported_metal_ligand', unsupported=True)
    for left, right in getattr(fold_input, 'bonded_atom_pairs', None) or ():
      if selected in (left[0], right[0]):
        raise _Unavailable('unsupported_explicit_ligand_link', unsupported=True)
    qnames, qelements, edges, triples, source = _declared_graph(chain, ccd)
    graph_signature = _digest([qnames, qelements, edges])
    slots = []
    for name, element in zip(qnames, qelements, strict=True):
      found = [i for i in li if str(names.flat[i]) == name
               and str(elements.flat[i]) == element]
      if len(found) != 1:
        raise _Unavailable('ligand_atom_mapping_mismatch')
      slots.append(found[0])
    if set(slots) != set(li) or len(set(residues.ravel()[li].astype(str))) != 1:
      raise _Unavailable('ligand_atom_mapping_mismatch')
    li = np.array(slots, int)
    lr = np.array([_VDW.get(e, np.nan) for e in qelements])
    bonds = np.array(edges, int).reshape(-1, 2)
    angles = np.array(triples, int).reshape(-1, 3)
    bt, at, ref_reasons, reference_signature = _reference(
        example, shape, li, bonds, angles)
  except _Unavailable as exc:
    chemistry_reason = exc.reason
    if exc.unsupported:
      unsupported = exc.reason
  except (ValueError, TypeError, AttributeError, IndexError) as exc:
    # Invalid prepared inputs are not evidence that a prediction is clean.
    chemistry_reason = 'invalid_prepared_layout_or_chemistry'
    if not shape:
      unsupported = 'invalid_prepared_layout'
  valid_ref = (chemistry_reason is None and not ref_reasons and len(li) > 0)
  provenance = {
      'schema_version': 1, 'evaluator': 'host_geometry_quality_v1',
      'thresholds': options.as_dict(),
      'threshold_interpretation': 'uncalibrated_engineering_limits',
      'comparison_roundoff': {
          'relative_float32_allowance': _EPS,
          'angle_degrees_allowance': _ANGLE_EPS},
      'reference_source': 'prepared_ref_pos',
      'reference_signature': reference_signature,
      'layout_signature': signature,
      'chemistry_source': source, 'chemistry_signature': graph_signature,
      'vdw_radii_scheme': 'element_vdw_angstrom_v1',
      'reference_geometry_valid': bool(valid_ref),
  }
  return Context(
      selected, signature, provenance, bool(valid_ref), options, shape,
      _readonly(li, int), _readonly(pi, int), _readonly(lr), _readonly(pr),
      _readonly(bonds, int), _readonly(angles, int), _readonly(bt), _readonly(at),
      chemistry_reason, ref_reasons, unsupported)


def _check(expected=None, **fields):
  return dict(status='unassessed', assessment_complete=False, reasons=[],
              expected_count=expected, assessed_count=0, flagged_count=0,
              **fields)


def _finish_check(check, complete, reasons, flags=0):
  check['assessment_complete'] = bool(complete)
  check['flagged_count'] = int(flags)
  check['reasons'] = list(dict.fromkeys(reasons))
  check['status'] = ('flagged' if flags else
                     'not_applicable' if complete and check['expected_count'] == 0
                     else 'pass' if complete else 'unassessed')
  return check


def _output(context, checks, reasons=()):
  reasons = list(reasons) + [r for check in checks.values()
                            for r in check['reasons']]
  complete = all(c['assessment_complete'] for c in checks.values())
  flagged = any(c['status'] == 'flagged' for c in checks.values())
  label = 'flagged' if flagged else 'no_flag' if complete else 'unassessed'
  if flagged and not complete:
    reasons.append('incomplete_assessment')
  return {
      'label': label, 'reasons': list(dict.fromkeys(reasons)),
      'assessment_complete': bool(complete),
      'ligand_chain': context.ligand_chain,
      'layout_signature': context.layout_signature,
      'reference_geometry_valid': context.reference_geometry_valid,
      'checks': checks, 'provenance': copy.deepcopy(context.provenance),
  }


def _unassessed(context, reason):
  # Keep the output schema stable even when layout/topology prevents all checks.
  fields = {
      'finite_coordinates': dict(
          ligand_nonfinite_atom_count=None, protein_nonfinite_atom_count=None,
          selected_ligand_heavy_atom_count=None, protein_heavy_atom_count=None),
      'bond_lengths': dict(
          max_relative_deviation=None,
          tolerance_relative=context.options.bond_relative_tolerance,
          invalid_reference_count=None, invalid_predicted_count=None),
      'bonded_angles': dict(
          max_absolute_deviation_degrees=None,
          tolerance_degrees=context.options.angle_tolerance_degrees,
          invalid_reference_count=None, invalid_predicted_count=None),
      'protein_overlaps': dict(
          clash_scale=context.options.clash_scale,
          selected_ligand_heavy_atom_count=None, protein_heavy_atom_count=None,
          unknown_radius_atom_count=None, min_distance_angstrom=None,
          max_overlap_angstrom=None),
  }
  return _output(context, {
      name: _finish_check(_check(**fields[name]), False, [reason])
      for name in _CHECK_NAMES
  }, [reason])


def _local_check(context, xyz, *, angle=False):
  indices = context._angles if angle else context._bonds
  targets = context._angle_targets if angle else context._bond_targets
  limit = (context.options.angle_tolerance_degrees if angle else
           context.options.bond_relative_tolerance)
  name = 'bonded_angle' if angle else 'bond_length'
  field = 'max_absolute_deviation_degrees' if angle else 'max_relative_deviation'
  result = _check(len(indices), **{
      field: None, 'tolerance_degrees' if angle else 'tolerance_relative': limit,
      'invalid_reference_count': 0, 'invalid_predicted_count': 0,
  })
  if context._chemistry_reason is not None:
    result['expected_count'] = None
    return _finish_check(result, False, [context._chemistry_reason])
  if not len(indices):
    # Reference failure still prevents an overall no_flag via the other check
    # or explicit reasons below (important for one-atom ligands).
    return _finish_check(result, not context._reference_reasons,
                         context._reference_reasons)
  with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
    values = (_angle_values(xyz, indices) if angle else np.linalg.norm(
        xyz[indices[:, 0]] - xyz[indices[:, 1]], axis=1))
    valid_ref = np.isfinite(targets)
    valid_pred = np.isfinite(values)
    usable = valid_ref & valid_pred
    deviations = np.abs(values[usable] - targets[usable])
    if not angle:
      deviations /= targets[usable]
    allowance = _ANGLE_EPS if angle else _EPS * max(1., limit)
    exceeded = deviations > limit + allowance
  result.update(
      assessed_count=int(usable.sum()),
      invalid_reference_count=int((~valid_ref).sum()),
      invalid_predicted_count=int((~valid_pred).sum()))
  if len(deviations):
    maximum = float(np.max(deviations))
    result[field] = maximum if math.isfinite(maximum) else None
  flags = int(exceeded.sum())
  reasons = list(context._reference_reasons)
  if not valid_pred.all():
    reasons.append(f'invalid_predicted_{name}_geometry')
    # Zero-length/nonfinite vectors cannot define a numerical angle; these
    # are explicit failures, not unassessed passes.
    flags += int((~valid_pred).sum())
  if exceeded.any():
    reasons.append(f'{name}_deviation')
  complete = bool(usable.all() and not context._reference_reasons)
  return _finish_check(result, complete, reasons, flags)


def _overlaps(context, ligand, protein):
  expected = len(ligand) * len(protein)
  result = _check(
      expected, clash_scale=context.options.clash_scale,
      selected_ligand_heavy_atom_count=len(ligand),
      protein_heavy_atom_count=len(protein),
      unknown_radius_atom_count=int(np.isnan(context._ligand_radii).sum()
                                    + np.isnan(context._protein_radii).sum()),
      min_distance_angstrom=None, max_overlap_angstrom=None)
  if not len(ligand):
    return _finish_check(result, False, ['no_observed_selected_ligand_atoms'])
  if not expected:
    return _finish_check(result, True, [])
  lv = np.isfinite(ligand).all(axis=1) & np.isfinite(context._ligand_radii)
  pv = np.isfinite(protein).all(axis=1) & np.isfinite(context._protein_radii)
  li, pi = np.flatnonzero(lv), np.flatnonzero(pv)
  minimum, maximum, flags, assessed = math.inf, 0., 0, 0
  block = context.options.protein_block_size
  # <=256 ligand rows even with the largest permitted protein block.
  for start in range(0, len(li), min(block, 256)):
    ls = li[start:start + min(block, 256)]
    for other in range(0, len(pi), block):
      ps = pi[other:other + block]
      with np.errstate(over='ignore', invalid='ignore'):
        distance = np.linalg.norm(
            ligand[ls, None, :] - protein[None, ps, :], axis=-1)
      valid = np.isfinite(distance)
      assessed += int(valid.sum())
      if not valid.any():
        continue
      threshold = context.options.clash_scale * (
          context._ligand_radii[ls, None] + context._protein_radii[None, ps])
      overlap = threshold - distance
      flags += int(np.sum(valid & (overlap > _EPS * np.maximum(1., threshold))))
      minimum = min(minimum, float(distance[valid].min()))
      maximum = max(maximum, float(overlap[valid].max()))
  result['assessed_count'] = assessed
  if assessed:
    result['min_distance_angstrom'] = minimum
    result['max_overlap_angstrom'] = maximum
  reasons = []
  if result['unknown_radius_atom_count']:
    reasons.append('unknown_vdw_radius')
  if assessed != expected:
    reasons.append('incomplete_protein_overlap_coverage')
  if flags:
    reasons.append('ligand_protein_overlap')
  return _finish_check(result, assessed == expected, reasons, flags)


def evaluate(context, positions, *, example=None) -> dict:
  """Return a JSON-safe annotation; never modifies predictions or context.

  ``example`` is recommended whenever the caller reuses a context: its layout
  signature is checked, but its reference geometry is intentionally ignored.
  Unsupported topology is a hard unassessed result (including metal ligands
  and explicit ligand links). Otherwise known nonfinite selected coordinates
  flag the model even when chemistry/reference coverage is incomplete.
  """
  if not isinstance(context, Context):
    raise TypeError('context must be Context')
  if example is not None:
    try:
      arrays, mask, protein = _layout_arrays(example)
      signature = _layout_signature(arrays, mask, protein)
    except (ValueError, TypeError, OverflowError):
      return _unassessed(context, 'layout_mismatch')
    if signature != context.layout_signature:
      return _unassessed(context, 'layout_mismatch')
  if context._unsupported_reason is not None:
    return _unassessed(context, context._unsupported_reason)
  try:
    raw = np.asarray(positions)
    if raw.dtype.kind not in 'fiu' or raw.shape != (*context._shape, 3):
      return _unassessed(context, 'positions_shape_or_dtype_mismatch')
    flat = raw.astype(np.float64).reshape(-1, 3)
  except (ValueError, TypeError, OverflowError):
    return _unassessed(context, 'positions_shape_or_dtype_mismatch')
  ligand, protein = flat[context._ligand_indices], flat[context._protein_indices]
  bad_l = int((~np.isfinite(ligand).all(axis=1)).sum())
  bad_p = int((~np.isfinite(protein).all(axis=1)).sum())
  finite = _check(
      len(ligand) + len(protein),
      ligand_nonfinite_atom_count=bad_l, protein_nonfinite_atom_count=bad_p,
      selected_ligand_heavy_atom_count=len(ligand),
      protein_heavy_atom_count=len(protein))
  finite['assessed_count'] = finite['expected_count']
  reasons = (['nonfinite_ligand_coordinates'] if bad_l else []) + (
      ['nonfinite_protein_coordinates'] if bad_p else [])
  if not len(ligand):
    reasons.append('no_observed_selected_ligand_atoms')
  _finish_check(finite, bool(len(ligand)), reasons, bad_l + bad_p)
  checks = {
      'finite_coordinates': finite,
      'bond_lengths': _local_check(context, ligand),
      'bonded_angles': _local_check(context, ligand, angle=True),
      'protein_overlaps': _overlaps(context, ligand, protein),
  }
  return _output(context, checks)
