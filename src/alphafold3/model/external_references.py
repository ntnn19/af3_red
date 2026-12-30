# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Load fixed CA references from manifests or explicitly opted-in templates.

Manifest version 1 requires ``references`` containing ``name``, ``mmcifPath``,
and ``chains``. Each chain mapping requires ``queryChain``, ``referenceChain``,
``queryIndices`` and ``referenceIndices``; its only optional field is the bool
``allowSequenceMismatch`` (default False). All other fields are rejected.

Query indices are zero-based positions in fold_input.chains[*].sequence, not
token indices: their target layout residue IDs are queryIndices + 1. Reference
indices enumerate the specified chain in the native Structure's
iter_residues(include_unresolved=True) order. The native parser builds this
residue table from _pdbx_poly_seq_scheme, including unresolved polymer residues;
indices are NOT positions in a resolved-atom list, author residue numbers, or
necessarily res_id - 1. Enumerated residues are joined to atoms by the native
(chain_id, res_id). Chain IDs are internal/label_asym_id, NEVER author IDs.

Mappings must be one-to-one within each reference, including across chain
mapping entries. No alignments or homomer permutations are inferred. By default,
mapped residues must match the query's one-letter sequence, using the standard
20 amino acids plus SEC/U, PYL/O, UNK/X and MSE/M. Other modifications require
allowSequenceMismatch=True, as do intentional substitutions. This check applies
even to unresolved residues. Missing reference or target CA atoms are excluded,
not assigned valid zero coordinates. Manifest references are assumed to be AF
predictions: their own raw CA B factors are pLDDT and must exceed plddt_min.
Embedded templates retain their existing confidence-independent behavior.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import numbers
from pathlib import Path

import numpy as np

from alphafold3.model import reference_confidence


_AMINO_ACIDS = dict(zip(
    (
        'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
        'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
        'SEC', 'PYL', 'UNK', 'MSE',
    ),
    'ARNDCQEGHILKMFPSTWYVUOXM',
    strict=True,
))
_PROTEIN_CHAIN = 'polypeptide(L)'


@dataclasses.dataclass(frozen=True)
class ExternalReferences:
  """Fixed CA coordinates; arrays returned by the loader are also read-only.

  positions retains all coordinate-covered CA atoms, including low-confidence
  ones. residue_mask is the final reliable support; coordinate_mask records
  coverage before gating. Embedded templates have identical coverage/support.
  """

  positions: np.ndarray  # float32 [reference, token, atom, xyz]
  residue_mask: np.ndarray  # bool [reference, token]
  names: tuple[str, ...]
  diagnostics: tuple[dict, ...] = ()
  # Geometry coverage before confidence gating; None for legacy direct objects.
  coordinate_mask: np.ndarray | None = None


def _object(value, required: set[str], optional: set[str], where: str) -> None:
  if not isinstance(value, dict):
    raise ValueError(f'{where} must be an object.')
  missing = required - value.keys()
  unknown = value.keys() - required - optional
  if missing or unknown:
    raise ValueError(
        f'{where}: missing fields {sorted(missing)};'
        f' unknown fields {sorted(unknown)}.'
    )


def _nonempty_list(value, where: str) -> None:
  if not isinstance(value, list) or not value:
    raise ValueError(f'{where} must be a nonempty list.')


def _string(value, where: str) -> None:
  if not isinstance(value, str) or not value.strip():
    raise ValueError(f'{where} must be a nonempty string.')


def _unique_json_object(pairs):
  result = {}
  for key, value in pairs:
    if key in result:
      raise ValueError(f'Duplicate JSON field {key!r}.')
    result[key] = value
  return result


def _reject_json_constant(value):
  raise ValueError(f'Nonfinite JSON constant {value!r} is not allowed.')


def _validate_manifest(manifest) -> None:
  _object(manifest, {'version', 'references'}, set(), 'manifest')
  if type(manifest['version']) is not int or manifest['version'] != 1:
    raise ValueError('manifest.version must be the integer 1.')
  _nonempty_list(manifest['references'], 'manifest.references')
  names = set()
  for ri, reference in enumerate(manifest['references']):
    where = f'references[{ri}]'
    _object(reference, {'name', 'mmcifPath', 'chains'}, set(), where)
    _string(reference['name'], f'{where}.name')
    if reference['name'] in names:
      raise ValueError(f'Duplicate reference name {reference["name"]!r}.')
    names.add(reference['name'])
    _string(reference['mmcifPath'], f'{where}.mmcifPath')
    _nonempty_list(reference['chains'], f'{where}.chains')
    assigned_query = set()
    assigned_reference = set()
    for ci, mapping in enumerate(reference['chains']):
      chain_where = f'{where}.chains[{ci}]'
      _object(
          mapping,
          {'queryChain', 'referenceChain', 'queryIndices', 'referenceIndices'},
          {'allowSequenceMismatch'},
          chain_where,
      )
      for field in ('queryChain', 'referenceChain'):
        _string(mapping[field], f'{chain_where}.{field}')
      if type(mapping.get('allowSequenceMismatch', False)) is not bool:
        raise ValueError(f'{chain_where}.allowSequenceMismatch must be a bool.')
      for field in ('queryIndices', 'referenceIndices'):
        _nonempty_list(mapping[field], f'{chain_where}.{field}')
        if any(type(i) is not int or i < 0 for i in mapping[field]):
          raise ValueError(
              f'{chain_where}.{field} must contain nonnegative integers'
              ' (not bools).'
          )
      if len(mapping['queryIndices']) != len(mapping['referenceIndices']):
        raise ValueError(f'{chain_where}: mapping array lengths must match.')
      for qi, rj in zip(
          mapping['queryIndices'], mapping['referenceIndices'], strict=True
      ):
        query_key = (mapping['queryChain'], qi)
        reference_key = (mapping['referenceChain'], rj)
        if query_key in assigned_query:
          raise ValueError(f'{where}: duplicate query assignment {query_key}.')
        if reference_key in assigned_reference:
          raise ValueError(
              f'{where}: ambiguous repeated reference assignment {reference_key}.'
          )
        assigned_query.add(query_key)
        assigned_reference.add(reference_key)


def _target_ca_slots(example: dict):
  """Return active target CA slots, protein chain IDs and dense output shape."""
  try:
    layout = example['token_atoms_layout'].item()
    chain_ids = np.asarray(layout.chain_id)
    res_ids = np.asarray(layout.res_id)
    atom_names = np.asarray(layout.atom_name)
    atom_mask = np.asarray(example['pred_dense_atom_mask'], dtype=bool)
    is_protein = np.asarray(example['is_protein'], dtype=bool)
  except (KeyError, AttributeError, TypeError, ValueError) as exc:
    raise ValueError('Invalid target atom layout or masks.') from exc
  if (
      atom_mask.ndim != 2
      or chain_ids.shape != atom_mask.shape
      or res_ids.shape != atom_mask.shape
      or atom_names.shape != atom_mask.shape
      or is_protein.shape != atom_mask.shape[:1]
  ):
    raise ValueError('Target layout must be [T,A], with is_protein [T].')
  protein_atoms = atom_mask & is_protein[:, None]
  protein_chains = set(chain_ids[protein_atoms].tolist())
  ca_slots = {}
  ca_tokens = set()
  for token, atom in np.argwhere(protein_atoms & (atom_names == 'CA')):
    chain = chain_ids[token, atom]
    res_id = res_ids[token, atom]
    if (
        not isinstance(res_id, numbers.Integral)
        or isinstance(res_id, (bool, np.bool_))
        or res_id < 1
    ):
      raise ValueError('Target CA residue IDs must be positive integers.')
    key = (chain, int(res_id))
    if key in ca_slots or int(token) in ca_tokens:
      raise ValueError(f'Ambiguous target CA slots for {key}.')
    ca_slots[key] = (int(token), int(atom))
    ca_tokens.add(int(token))
  return ca_slots, protein_chains, atom_mask.shape


def _parse_structure(path: Path, *, text: str | None = None):
  """Import native AF3 only when a validated manifest actually needs parsing."""
  if text is None:
    text = path.read_text(encoding='utf-8')
  return _parse_mmcif(
      reference_confidence.parsing_text(text)
  )


def _parse_mmcif(mmcif: str):
  """Use the same native parsing policy for both fixed-reference sources."""
  structure = importlib.import_module('alphafold3.structure')
  return structure.from_mmcif(
      mmcif,
      fix_mse_residues=True,
      include_water=False,
      include_other=False,
      include_bonds=False,
      model_id=structure.ModelID.FIRST,
  )


def load_template_references(
    example: dict, fold_input, *, allow_sequence_mismatch: bool = False
) -> ExternalReferences:
  """Reuse each protein template as an independent fixed reference.

  Does not modify fold_input, templates, mappings, MSA or ligand inputs.
  Each embedded structure must contain exactly one protein chain; entries in
  different protein chains are never implicitly grouped into a complex.
  Consumes every raw template present at inference, not the capped feature set.
  """
  if type(allow_sequence_mismatch) is not bool:
    raise ValueError('allow_sequence_mismatch must be a bool.')
  references = []
  mmcifs = {}
  for chain in fold_input.protein_chains:
    for index, template in enumerate(chain.templates or ()):
      name = f'template:{chain.id}:{index + 1}'
      _string(template.mmcif, f'{name}.mmcif')
      try:
        pairs = list(template.query_to_template_map.items())
      except AttributeError as exc:
        raise ValueError(f'{name}: template mapping must be a mapping.') from exc
      reference = {
          'name': name,
          # Internal validation placeholder only: no path is written or read.
          'mmcifPath': '<embedded template>',
          'chains': [{
              'queryChain': chain.id,
              'referenceChain': '<inferred single protein chain>',
              'queryIndices': [qi for qi, _ in pairs],
              'referenceIndices': [rj for _, rj in pairs],
              'allowSequenceMismatch': allow_sequence_mismatch,
          }],
      }
      references.append(reference)
      mmcifs[name] = template.mmcif
  if not references:
    raise ValueError(
        '--repulsion_from_templates requires at least one protein template'
        ' in the input passed to inference.'
    )
  # Reuse strict nonempty/integer/one-to-one validation before native parsing.
  _validate_manifest({'version': 1, 'references': references})

  def parse_template(reference):
    where = reference['name']
    parsed = _parse_mmcif(mmcifs[where])
    chains = {
        residue['chain_id']
        for residue in parsed.iter_residues(include_unresolved=True)
        if residue['chain_type'] == _PROTEIN_CHAIN
    }
    if len(chains) != 1:
      raise ValueError(
          f'{where}: template must contain exactly one protein chain;'
          f' found {len(chains)}. Use a manifest for explicitly grouped complexes.'
      )
    reference['chains'][0]['referenceChain'] = next(iter(chains))
    return parsed

  try:
    return _load_mapped_references(references, example, fold_input, parse_template)
  except ValueError as exc:
    if 'sequence mismatch' in str(exc) and not allow_sequence_mismatch:
      raise ValueError(
          f'{exc} For intentional template substitutions/nonstandard residues,'
          ' set --repulsion_allow_template_sequence_mismatch=true.'
      ) from exc
    raise


def combine_references(*groups: ExternalReferences | None):
  """Concatenate fixed sources in argument order, without merging or deduping."""
  groups = tuple(group for group in groups if group is not None)
  if not groups:
    return None
  names = tuple(name for group in groups for name in group.names)
  if len(set(names)) != len(names):
    raise ValueError(
        'Fixed reference names overlap between sources; rename manifest entries.'
    )
  if len(groups) == 1:
    return groups[0]
  if any(group.positions.shape[1:] != groups[0].positions.shape[1:]
         or group.residue_mask.shape[1:] != groups[0].residue_mask.shape[1:]
         for group in groups):
    raise ValueError('Fixed reference sources have incompatible target layouts.')
  positions = np.concatenate([group.positions for group in groups], axis=0)
  residue_mask = np.concatenate([group.residue_mask for group in groups], axis=0)
  coordinate_mask = np.concatenate([
      group.residue_mask if group.coordinate_mask is None else group.coordinate_mask
      for group in groups
  ], axis=0)
  positions.setflags(write=False)
  residue_mask.setflags(write=False)
  coordinate_mask.setflags(write=False)
  return ExternalReferences(
      positions, residue_mask, names,
      diagnostics=tuple(record for group in groups for record in group.diagnostics),
      coordinate_mask=coordinate_mask,
  )


def _reference_tables(parsed, requested_chains: set[str], where: str):
  residues = {chain: [] for chain in requested_chains}
  residue_keys = set()
  for residue in parsed.iter_residues(include_unresolved=True):
    chain = residue['chain_id']
    if chain not in requested_chains:
      continue
    if residue['chain_type'] != _PROTEIN_CHAIN:
      raise ValueError(f'{where}: reference chain {chain!r} is not protein.')
    key = (chain, residue['res_id'])
    if key in residue_keys:
      raise ValueError(f'{where}: ambiguous reference residue ID {key}.')
    residue_keys.add(key)
    residues[chain].append(residue)
  for chain, chain_residues in residues.items():
    if not chain_residues:
      raise ValueError(
          f'{where}: reference protein chain {chain!r} not found;'
          ' use internal/label_asym_id, not author chain IDs.'
      )
  ca_atoms = {}
  for atom in parsed.iter_atoms():
    key = (atom['chain_id'], atom['res_id'])
    if key not in residue_keys or atom['atom_name'] != 'CA':
      continue
    if key in ca_atoms:
      raise ValueError(f'{where}: ambiguous multiple reference CA atoms at {key}.')
    ca_atoms[key] = (atom['atom_x'], atom['atom_y'], atom['atom_z'])
  return residues, ca_atoms


def load_external_references(
    manifest_path: str | Path, example: dict, fold_input, *, plddt_min=60.
) -> ExternalReferences:
  """Load references in manifest order, without creating or changing templates.

  Relative mmcifPath values resolve against the manifest's directory. Only the
  first mmCIF model is used (native ModelID.FIRST, not necessarily model ID 1).
  Each reference must retain >=3 reliable, non-collinear mapped CA positions
  (centered coordinate rank >=2) in active protein target CA slots. The caller
  must revalidate geometry after any subsequent fit-chain masking.
  Every manifest reference is assumed to be an AlphaFold prediction. Its own
  observed mapped CA confidence must be explicitly finite in 0..100 and strictly
  greater than plddt_min (default 60); coordinate coverage is recorded separately.

  Raises:
    ReferenceConfidenceError: Missing/invalid own CA confidence or cutoff.
    ValueError: Invalid schema, mapping, sequence, target or reference geometry.
    OSError: A manifest or mmCIF file could not be read.
    ImportError: The native AF3 parser is unavailable.
  """
  manifest_path = Path(manifest_path)
  manifest = json.loads(
      manifest_path.read_text(encoding='utf-8'),
      object_pairs_hook=_unique_json_object,
      parse_constant=_reject_json_constant,
  )
  _validate_manifest(manifest)
  plddt_min = reference_confidence.validate_cutoff(plddt_min)
  confidence_texts = {}

  def parse_reference(reference):
    path = Path(reference['mmcifPath'])
    if not path.is_absolute():
      path = manifest_path.parent / path
    text = path.read_text(encoding='utf-8')
    confidence_texts[reference['name']] = text
    return _parse_structure(path, text=text)

  return _load_mapped_references(
      manifest['references'], example, fold_input, parse_reference,
      confidence_texts=confidence_texts, plddt_min=plddt_min,
  )


def _load_mapped_references(
    references, example, fold_input, parse_reference, *,
    confidence_texts=None, plddt_min=60.,
):
  """Shared mapping, sequence, target-availability and geometry validation."""
  ca_slots, protein_chains, dense_shape = _target_ca_slots(example)
  query_chains = {}
  for chain in fold_input.chains:
    if chain.id in query_chains:
      raise ValueError(f'Ambiguous duplicate query chain ID {chain.id!r}.')
    query_chains[chain.id] = chain

  positions = np.zeros(
      (len(references), *dense_shape, 3), dtype=np.float32
  )
  residue_mask = np.zeros(positions.shape[:2], dtype=np.bool_)
  coordinate_mask = np.zeros_like(residue_mask)
  diagnostics = []
  for ri, reference in enumerate(references):
    where = f'reference {reference["name"]!r}'
    # Check full-query bounds before loading the native parser.
    for mapping in reference['chains']:
      query_id = mapping['queryChain']
      chain = query_chains.get(query_id)
      sequence = getattr(chain, 'sequence', None)
      if not isinstance(sequence, str) or query_id not in protein_chains:
        raise ValueError(f'{where}: query protein chain {query_id!r} not found.')
      if any(i >= len(sequence) for i in mapping['queryIndices']):
        raise ValueError(f'{where}: queryIndices out of bounds for {query_id!r}.')
    parsed = parse_reference(reference)
    residues, ca_atoms = _reference_tables(
        parsed, {m['referenceChain'] for m in reference['chains']}, where
    )
    mapped_keys = set()
    mapped_slots = []
    for mapping in reference['chains']:
      query_id = mapping['queryChain']
      reference_id = mapping['referenceChain']
      sequence = query_chains[query_id].sequence
      chain_residues = residues[reference_id]
      for qi, rj in zip(
          mapping['queryIndices'], mapping['referenceIndices'], strict=True
      ):
        if rj >= len(chain_residues):
          raise ValueError(
              f'{where}: referenceIndices out of bounds for {reference_id!r}.'
          )
        residue = chain_residues[rj]
        key = (reference_id, residue['res_id'])
        mapped_keys.add(key)
        letter = _AMINO_ACIDS.get(residue['res_name'])
        if (
            not mapping.get('allowSequenceMismatch', False)
            and (letter is None or sequence[qi] != letter)
        ):
          raise ValueError(
              f'{where}: sequence mismatch at query {query_id}[{qi}]'
              f' ({sequence[qi]}) / reference {reference_id}[{rj}]'
              f' ({residue["res_name"]}); intentional substitutions or'
              ' nonstandard residues require allowSequenceMismatch=true.'
          )
        xyz = ca_atoms.get(key)
        if xyz is None:
          continue  # Unresolved or resolved residue lacking CA.
        with np.errstate(over='ignore', invalid='ignore'):
          xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
          raise ValueError(
              f'{where}: nonfinite or invalid observed CA at'
              f' {reference_id}[{rj}].'
          )
        slot = ca_slots.get((query_id, qi + 1))
        if slot is None:
          continue  # No active CA in this target layout (e.g. missing/cropped).
        token, atom = slot
        positions[ri, token, atom] = xyz
        residue_mask[ri, token] = True
        coordinate_mask[ri, token] = True
        mapped_slots.append((key, token, atom))
    context = ''
    if confidence_texts is not None:
      keep, record = reference_confidence.assess(
          confidence_texts[reference['name']], parsed, mapped_keys,
          cutoff=plddt_min, where=where,
      )
      for key, token, _ in mapped_slots:
        residue_mask[ri, token] = keep[key]
      record = dict(
          record, name=reference['name'],
          coordinate_coverage=int(coordinate_mask[ri].sum()),
          reliable_coordinate_coverage=int(residue_mask[ri].sum()),
      )
      diagnostics.append(record)
      context = (
          f' after own CA pLDDT > {plddt_min:g}'
          f' ({record["coordinate_coverage"]} coordinate-covered,'
          f' {record["reliable_coordinate_coverage"]} reliable,'
          f' {record["excluded_low_confidence"]} low-confidence excluded)'
      )
    observed = [
        positions[ri, token, atom]
        for _, token, atom in mapped_slots if residue_mask[ri, token]
    ]
    if len(observed) < 3:
      raise ValueError(
          f'{where}: need at least 3 observed mapped CA positions{context}.'
      )
    xyz = np.asarray(observed, dtype=np.float64)
    if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
      raise ValueError(
          f'{where}: mapped CA positions are collinear (rank < 2){context}.'
      )
  positions.setflags(write=False)
  residue_mask.setflags(write=False)
  coordinate_mask.setflags(write=False)
  return ExternalReferences(
      positions=positions,
      residue_mask=residue_mask,
      names=tuple(r['name'] for r in references),
      diagnostics=tuple(diagnostics),
      coordinate_mask=coordinate_mask,
  )
