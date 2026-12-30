# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Own-CA confidence for manifest references assumed to be AF predictions.

No provenance inference is performed: an experimental-looking B factor is still
interpreted as pLDDT under the manifest's AlphaFold-only assumption. Embedded
templates must not call this policy. Native dependencies are imported lazily.
"""

from __future__ import annotations

import importlib
import math
import numbers

import numpy as np


_SOURCE = '_atom_site.B_iso_or_equiv'
_PROTEIN_CHAIN = 'polypeptide(L)'


class ReferenceConfidenceError(ValueError):
  """A manifest reference's own CA confidence is missing or invalid."""


def validate_cutoff(value) -> float:
  """Require a real finite scalar pLDDT cutoff in the inclusive range 0..100."""
  try:
    array = np.asarray(value)
  except (TypeError, ValueError, OverflowError) as exc:
    raise ReferenceConfidenceError(
        'plddt_min must be a finite scalar in 0..100.'
    ) from exc
  if array.ndim or array.dtype.kind not in 'iuf':
    raise ReferenceConfidenceError('plddt_min must be a finite scalar in 0..100.')
  cutoff = float(array)
  if not math.isfinite(cutoff) or not 0. <= cutoff <= 100.:
    raise ReferenceConfidenceError('plddt_min must be a finite scalar in 0..100.')
  return cutoff


def _read_cif(text):
  # Use the same tokenizer as the structure parser, never whitespace splitting
  # or an ad-hoc CIF parser (quoted values and multiline fields are legal).
  return importlib.import_module('alphafold3.cpp').cif_dict.from_string(text)


def parsing_text(text: str) -> str:
  """Supply finite B factors for native structure parsing only.

  Native parsing requires this column and finite float32 values before mapped CA
  rows are known, even for irrelevant atoms. Supply zero placeholders for absent,
  invalid or overflowed values; NaN markers are not sufficient for Structure.
  Underflowed zeros are canonicalized to avoid native conversion errors. Only
  this confidence column changes: row order, identities and selection inputs are
  preserved. Callers MUST retain the original text and pass it to assess, which
  validates the exact selected raw rows without defaults. These placeholders do
  not repair confidence semantically. Embedded templates do not use this adapter.
  """
  cif = _read_cif(text)
  if _SOURCE not in cif:
    # Count every original atom_site row, including unselected altlocs/models.
    values = ['0'] * len(cif.get('_atom_site.label_atom_id', []))
    return cif.copy_and_update({_SOURCE: values}).to_string()
  values = list(cif[_SOURCE])
  changed = False
  for index, value in enumerate(values):
    try:
      raw_number = float(value)
      with np.errstate(over='ignore', invalid='ignore'):
        number = np.float32(raw_number)
      # Overflow spellings such as '1e10000' may fail native SimpleAtof even
      # though Python float accepts them as infinity.
      readable = math.isfinite(raw_number) and np.isfinite(number)
    except (TypeError, ValueError, OverflowError):
      readable = False
    if not readable:
      values[index] = '0'
      changed = True
    elif number == 0 and value not in ('0', '0.0', '-0', '-0.0'):
      values[index] = '0'
      changed = True
  return cif.copy_and_update({_SOURCE: values}).to_string() if changed else text


def assess(
    text, parsed, mapped_residues, *, cutoff=60., where='reference'
) -> tuple[dict[tuple[str, int], bool], dict]:
  """Return independent protein reliability decisions and JSON-safe counts.

  mapped_residues contains unique native (label chain_id, res_id) keys, NOT
  zero-based manifest indices or author numbering. Missing CA atoms return
  False; only observed mapped protein CA atoms require confidence. The native
  Structure's atom_key is the original zero-based atom_site row selected AFTER
  first-model/altloc resolution (not _atom_site.id). Reading that exact raw row
  avoids guessing which altloc, model, or parser-default B factor was selected.

  Unmapped atoms, non-CA atoms, nonprotein chains, and unselected alternate
  locations/models do not participate in confidence validation. In particular,
  parsed atom_b_factor is deliberately not a substitute for missing raw data.
  """
  cutoff = validate_cutoff(cutoff)
  requested = set(mapped_residues)
  protein_keys = {
      (residue['chain_id'], residue['res_id'])
      for residue in parsed.iter_residues(include_unresolved=True)
      if residue['chain_type'] == _PROTEIN_CHAIN
  }
  requested &= protein_keys
  keep = {key: False for key in requested}
  atoms = {}
  for atom in parsed.iter_atoms():
    key = (atom['chain_id'], atom['res_id'])
    if key not in requested or atom['atom_name'] != 'CA':
      continue
    if key in atoms:
      raise ReferenceConfidenceError(
          f'{where}: ambiguous multiple observed mapped CA atoms at {key}.'
      )
    atoms[key] = atom

  if atoms:
    cif = _read_cif(text)
    chains = cif.get('_atom_site.label_asym_id', [])
    residues = cif.get('_atom_site.label_seq_id', [])
    names = cif.get('_atom_site.label_atom_id', [])
    models = cif.get('_atom_site.pdbx_PDB_model_num', [])
    confidence = cif.get(_SOURCE, [])
    for key, atom in atoms.items():
      row = atom.get('atom_key')
      if (
          not isinstance(row, numbers.Integral)
          or isinstance(row, (bool, np.bool_))
          or row < 0
          or any(row >= len(column) for column in (chains, residues, names))
      ):
        raise ReferenceConfidenceError(
            f'{where}: cannot identify original atom_site row for mapped CA {key}.'
        )
      row = int(row)
      try:
        same_residue = int(residues[row]) == key[1]
      except (TypeError, ValueError, OverflowError):
        same_residue = False
      if (
          chains[row] != key[0] or names[row] != 'CA' or not same_residue
          or (models and (row >= len(models) or models[row] != models[0]))
      ):
        raise ReferenceConfidenceError(
            f'{where}: original atom_site row {row} does not match'
            f' first-model mapped CA {key}.'
        )
      raw = confidence[row] if row < len(confidence) else None
      try:
        value = float(raw)
      except (TypeError, ValueError, OverflowError):
        value = math.nan
      if not math.isfinite(value) or not 0. <= value <= 100.:
        raise ReferenceConfidenceError(
            f'{where}: missing or invalid own CA pLDDT at {key}'
            f' (atom_site row {row}, {_SOURCE}={raw!r});'
            ' require an explicit finite value in 0..100.'
        )
      keep[key] = value > cutoff

  retained = sum(keep.values())
  return keep, {
      'source': _SOURCE,
      'policy': 'assumed_alphafold_prediction',
      'protein_only': True,
      'cutoff': cutoff,
      'comparison': '>',
      'mapped_residues': len(requested),
      'observed_ca': len(atoms),
      'missing_ca': len(requested) - len(atoms),
      'retained': retained,
      'excluded_low_confidence': len(atoms) - retained,
  }
