# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0.
"""Chemical correspondence and host banks for mapping-conditioned ligand bias.

The legacy C-alpha loaders/bank are deliberately not changed.  This module
retains named heavy atoms from the native FIRST-model structure, resolves
ligand connectivity from the configured CCD (or the input SMILES), and scans
all element/connectivity isomorphisms.  Bond orders and stereochemistry are
ignored for symmetry, as in OpenStructure.  Protein atom names are fixed.

Only whole, single-component, noncovalent ligands with at least two heavy atoms
are supported. The v7 reference-only connectivity fallback can use CIF SMILES
or distance perception if CCD connectivity is absent. Unresolved or ambiguous
chemistry is a recorded skip, not a guessed pose, substructure or fallback metric.
"""
from __future__ import annotations

import collections
import dataclasses
import importlib
import json
import logging
from pathlib import Path

import numpy as np
from rdkit import Chem

from alphafold3.model import external_references as er
from alphafold3.model import history_admission as ha
from alphafold3.model import ligand_metrics as lm
from alphafold3.model import reference_confidence as rc


class Unscorable(ValueError):
  """A reference/chemical comparison cannot supply the requested metric."""


def canonical_metric(value):
  aliases = {
      'ca_rmsd': 'ca_rmsd', 'bisymrmsd': 'bisymrmsd',
      'lddt_pli': 'lddt_pli',
  }
  try:
    return aliases[value.lower()]
  except (KeyError, AttributeError) as exc:
    raise ValueError(f'Unknown repulsion metric {value!r}.') from exc


def _graph(names, elements, bonds):
  """Build an element/connectivity-only RDKit graph, preserving named order."""
  if len(names) != len(set(names)) or len(names) < 2:
    raise Unscorable('ligand must have unique names and at least two heavy atoms')
  if len(names) != len(elements):
    raise Unscorable('ligand atom elements/names do not match')
  indices = {name: i for i, name in enumerate(names)}
  builder = Chem.RWMol()
  table = Chem.GetPeriodicTable()
  for element in elements:
    number = table.GetAtomicNumber(str(element).title())
    if number <= 1:
      raise Unscorable('ligand graph must contain heavy atoms only')
    atom = Chem.Atom(number)
    atom.SetNoImplicit(True)
    builder.AddAtom(atom)
  seen = set()
  for left, right in bonds:
    if left not in indices or right not in indices:
      continue  # CCD hydrogen bonds are irrelevant to a heavy-atom graph.
    pair = tuple(sorted((indices[left], indices[right])))
    if pair[0] == pair[1] or pair in seen:
      raise Unscorable('duplicate or self ligand bond')
    seen.add(pair)
    builder.AddBond(*pair, Chem.BondType.SINGLE)
  molecule = builder.GetMol()
  molecule.UpdatePropertyCache(strict=False)
  if not seen or len(Chem.GetMolFrags(molecule)) != 1:
    raise Unscorable('ligand graph is disconnected or has no connectivity')
  return molecule


def _ccd_graph(component, ccd):
  entry = ccd.get(component)
  if entry is None:
    raise Unscorable(f'no CCD connectivity for ligand component {component!r}')
  try:
    raw_names = list(entry['_chem_comp_atom.atom_id'])
    raw_elements = list(entry['_chem_comp_atom.type_symbol'])
    if len(raw_names) != len(raw_elements):
      raise Unscorable('inconsistent CCD atom arrays')
    selected = [(n, e) for n, e in zip(raw_names, raw_elements, strict=True)
                if e.upper() not in ('H', 'D')]
    names, elements = map(list, zip(*selected, strict=True))
    left = entry.get('_chem_comp_bond.atom_id_1', [])
    right = entry.get('_chem_comp_bond.atom_id_2', [])
    bonds = list(zip(left, right, strict=True))
    if any(a not in raw_names or b not in raw_names for a, b in bonds):
      raise Unscorable('CCD bond refers to an unknown atom')
  except (KeyError, TypeError, ValueError) as exc:
    raise Unscorable(f'invalid CCD graph for {component!r}: {exc}') from exc
  return names, elements, _graph(names, elements, bonds)


# Single-bond covalent radii in Angstrom for distance-based bond perception.
_COVALENT_RADII = {
    'B': .84, 'C': .77, 'N': .71, 'O': .66, 'F': .57, 'NA': 1.54, 'MG': 1.3,
    'AL': 1.18, 'SI': 1.11, 'P': 1.07, 'S': 1.05, 'CL': 1.02, 'K': 2.03,
    'CA': 1.38, 'ZN': 1.22, 'SE': 1.2, 'BR': 1.2, 'I': 1.39,
}


def _cif_component_smiles(text, component):
  """Return the component's declared SMILES from the reference cif, or None."""
  try:
    mmcif = importlib.import_module('alphafold3.cpp').cif_dict.from_string(text)
    ids = mmcif.get('_chem_comp.comp_id', [])
    smiles = mmcif.get('_chem_comp.pdbx_smiles', [])
    if isinstance(ids, str):
      ids = [ids]
    if isinstance(smiles, str):
      smiles = [smiles]
    for cid, smi in zip(ids, smiles, strict=True):
      if cid == component and smi not in ('?', '.', ''):
        return str(smi)
  except (ValueError, TypeError, RuntimeError):
    return None
  return None


def _distance_graph(names, elements, coords):
  """Perceive single bonds from reference coordinates (last-resort route)."""
  radii = [_COVALENT_RADII.get(str(element).upper()) for element in elements]
  if any(radius is None for radius in radii):
    raise Unscorable('no covalent radius for reference ligand element')
  bonds = []
  for i in range(len(names)):
    for j in range(i + 1, len(names)):
      distance = float(np.linalg.norm(coords[i] - coords[j]))
      if distance <= radii[i] + radii[j] + .45:
        bonds.append((names[i], names[j]))
  return _graph(names, elements, bonds)


def _reference_component_graph(text, res_name, chain, resid, atoms_by_residue):
  """Synthesize a reference ligand graph when the CCD has no such component.

  Primary route: the component's own `_chem_comp.pdbx_smiles` in the reference
  cif, named exactly as AF3 names query SMILES so it matches the HETATM records.
  Last-resort route: distance-based bond perception from the reference
  coordinates.  Both routes are verified downstream against the observed
  reference atoms and the query chemistry before any use.
  """
  smiles = _cif_component_smiles(text, res_name)
  atoms = atoms_by_residue.get((chain, resid), [])
  if smiles is not None:
    try:
      names, elements, graph = _smiles_graph(smiles)
      observed = {a['atom_name'] for a in atoms
                  if str(a['atom_element']).upper() not in ('H', 'D')}
      if set(names) == observed:
        return names, elements, graph, 'cif_smiles'
      logging.info('Reference component %s SMILES names do not match the cif '
                   'atoms; falling back to distance perception.', res_name)
    except Unscorable as exc:
      logging.info('Reference component %s SMILES route failed (%s); falling '
                   'back to distance perception.', res_name, exc)
  heavy = [a for a in atoms
           if str(a['atom_element']).upper() not in ('H', 'D')]
  names = [str(a['atom_name']) for a in heavy]
  elements = [str(a['atom_element']) for a in heavy]
  coords = np.asarray([[a['atom_x'], a['atom_y'], a['atom_z']] for a in heavy],
                      np.float32)
  if not np.isfinite(coords).all():
    raise Unscorable('reference ligand has nonfinite coordinates')
  graph = _distance_graph(names, elements, coords)
  return names, elements, graph, 'cif_distances'


def _smiles_graph(smiles):
  """Heavy-atom graph from SMILES, using precisely AF3's graph-order naming."""
  molecule = Chem.MolFromSmiles(smiles)
  if molecule is None:
    raise Unscorable('invalid ligand SMILES')
  # Use precisely AF3's graph-order naming, including explicit H traversal.
  molecule = Chem.AddHs(molecule)
  counts = collections.Counter()
  all_names = []
  for atom in molecule.GetAtoms():
    symbol = atom.GetSymbol().upper()
    counts[symbol] += 1
    all_names.append(f'{symbol}{counts[symbol]}')
  heavy = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() > 1]
  names = [all_names[i] for i in heavy]
  elements = [molecule.GetAtomWithIdx(i).GetSymbol() for i in heavy]
  bonds = [(all_names[b.GetBeginAtomIdx()], all_names[b.GetEndAtomIdx()])
           for b in molecule.GetBonds()]
  return names, elements, _graph(names, elements, bonds)


def _query_graph(chain, ccd):
  if getattr(chain, 'smiles', None) is not None:
    try:
      return _smiles_graph(chain.smiles)
    except Unscorable as exc:
      raise Unscorable(f'invalid query ligand SMILES: {exc}') from exc
  codes = getattr(chain, 'ccd_ids', None)
  if codes is None or len(codes) != 1:
    raise Unscorable('only single-component query ligands are supported')
  return _ccd_graph(codes[0], ccd)


def _isomorphisms(target, query, cap):
  """Return ALL target atom indices in query order, or refuse cap overflow."""
  if (target.GetNumAtoms() != query.GetNumAtoms()
      or target.GetNumBonds() != query.GetNumBonds()):
    return ()
  mappings = target.GetSubstructMatches(
      query, uniquify=False, useChirality=False, maxMatches=cap + 1
  )
  if len(mappings) > cap:
    raise Unscorable(f'ligand symmetry cap {cap} exceeded (no truncation)')
  return tuple(sorted(set(mappings)))


def _layout_arrays(example):
  layout = example['token_atoms_layout'].item()
  mask = np.asarray(example['pred_dense_atom_mask'], bool)
  shape = mask.shape
  if mask.ndim != 2 or not all(shape):
    raise ValueError('Target atom mask must have nonempty shape [T,A].')
  arrays = tuple(np.asarray(getattr(layout, field)) for field in (
      'chain_id', 'res_id', 'atom_name', 'atom_element'))
  if any(array.shape != shape for array in arrays):
    raise ValueError('Target atom layout must have matching [T,A] arrays.')
  protein = np.asarray(example['is_protein'], bool)
  if protein.shape != shape[:1]:
    raise ValueError('is_protein must have shape [T].')
  if np.any(mask & np.isin(np.char.upper(arrays[3].astype(str)), ['', '?', '.'])):
    raise ValueError('Active target atoms require element identities.')
  return arrays, mask, protein


def _layout_signature(example):
  arrays, mask, protein = _layout_arrays(example)
  return tuple(np.array(a, copy=True) for a in (*arrays, mask, protein))


def make_context(example, fold_input, ccd, fit_mask, *, ligand_chain=None,
                 max_symmetries=4096):
  """Return (array context, chemistry metadata, optional skip reason).

  Multiple eligible ligands require a selector.  A chemically unsupported query
  returns a disabled context so an all-skipped prediction remains possible.
  """
  if type(max_symmetries) is not int or max_symmetries < 1:
    raise ValueError('max_symmetries must be a positive integer.')
  (chains, residues, names, elements), mask, is_protein = _layout_arrays(example)
  fit_mask = np.asarray(fit_mask, bool)
  if fit_mask.shape != mask.shape:
    raise ValueError('fit_mask must have shape [T,A] matching the target.')
  heavy = mask & ~np.isin(np.char.upper(elements.astype(str)), ['H', 'D', ''])
  protein_mask = heavy & is_protein[:, None] & fit_mask
  protein_indices = np.flatnonzero(protein_mask)
  keys = [(str(chains.flat[i]), int(residues.flat[i])) for i in protein_indices]
  unique_keys = {key: i for i, key in enumerate(dict.fromkeys(keys))}
  protein_names = names.ravel()[protein_indices]
  context = {
      'protein_indices': protein_indices.astype(np.int32),
      'protein_residue_ids': np.asarray([unique_keys[k] for k in keys], np.int32),
      'ca_indices': np.flatnonzero(protein_names == 'CA').astype(np.int32),
      'backbone_indices': np.flatnonzero(np.isin(
          protein_names, ['N', 'CA', 'C', 'O'])).astype(np.int32),
      'ligand_indices': np.zeros(0, np.int32),
      'permutations': np.zeros((0, 0), np.int32),
      'model_atom_mask': mask.copy(),
      'supported': np.asarray(False),
  }
  # Repeated atom identities would make protein correspondence ambiguous.
  identities = [(str(chains.flat[i]), int(residues.flat[i]), str(names.flat[i]))
                for i in np.flatnonzero(heavy)]
  if len(identities) != len(set(identities)):
    raise ValueError('Target atom layout contains duplicate heavy-atom identities.')
  candidates = []
  failures = {}
  ligand_chains = list(getattr(fold_input, 'ligand_chains', ()) or
                       getattr(fold_input, 'ligands', ()) or ())
  if not ligand_chains:
    ligand_chains = [c for c in fold_input.chains if
                     hasattr(c, 'smiles') or hasattr(c, 'ccd_ids')]
  if ligand_chain is not None:
    ligand_chains = [c for c in ligand_chains if c.id == ligand_chain]
    if not ligand_chains:
      raise ValueError(f'Query ligand chain {ligand_chain!r} not found.')
  for chain in ligand_chains:
    try:
      for left, right in getattr(fold_input, 'bonded_atom_pairs', None) or ():
        if chain.id in (left[0], right[0]):
          raise Unscorable('explicitly bonded/covalent query ligands unsupported')
      qnames, qelements, graph = _query_graph(chain, ccd)
      slots = []
      for name, element in zip(qnames, qelements, strict=True):
        found = np.flatnonzero(heavy & (chains == chain.id) & (names == name))
        if len(found) != 1:
          raise Unscorable(f'missing/ambiguous target ligand atom {name!r}')
        index = int(found[0])
        if str(elements.flat[index]).upper() != element.upper():
          raise Unscorable(f'target ligand element mismatch at {name!r}')
        slots.append(index)
      all_slots = np.flatnonzero(heavy & (chains == chain.id))
      if set(all_slots) != set(slots):
        raise Unscorable('target ligand is not the complete named query graph')
      permutations = _isomorphisms(graph, graph, max_symmetries)
      if not permutations:
        raise Unscorable('query ligand graph has no self-isomorphism')
      candidates.append((chain.id, qnames, graph, slots, permutations))
    except (Unscorable, RuntimeError) as exc:
      failures[chain.id] = str(exc)
  if len(candidates) > 1:
    raise ValueError(
        'Multiple eligible query ligands; set --repulsion_ligand_chain to one of '
        + ', '.join(c[0] for c in candidates)
    )
  if not candidates:
    reason = '; '.join(f'{key}: {value}' for key, value in failures.items())
    return context, None, reason or 'no eligible query ligand'
  selected, qnames, graph, slots, permutations = candidates[0]
  context.update(
      ligand_indices=np.asarray(slots, np.int32),
      permutations=np.asarray(permutations, np.int32),
      supported=np.asarray(True),
  )
  return context, {
      'chain': selected, 'names': qnames, 'graph': graph,
      'max_symmetries': max_symmetries,
  }, None


def _read_manifest(path):
  path = Path(path)
  manifest = json.loads(
      path.read_text(encoding='utf-8'), object_pairs_hook=er._unique_json_object,
      parse_constant=er._reject_json_constant)
  # V1 plus this single ligand-mode-only optional field; CA schema unchanged.
  validation_copy = []
  if isinstance(manifest, dict) and isinstance(manifest.get('references'), list):
    for reference in manifest['references']:
      if not isinstance(reference, dict):
        validation_copy.append(reference)
        continue
      entry = dict(reference)
      selector = entry.pop('referenceLigandChain', None)
      if 'referenceLigandChain' in reference:
        er._string(selector, 'referenceLigandChain')
      validation_copy.append(entry)
    er._validate_manifest({**manifest, 'references': validation_copy})
  else:
    er._validate_manifest(manifest)
  entries = []
  for reference in manifest['references']:
    entry = dict(reference)
    source = Path(entry['mmcifPath'])
    entry['_path'] = source if source.is_absolute() else path.parent / source
    entries.append(entry)
  return entries


def _template_entries(fold_input, allow_mismatch):
  entries = []
  for chain in fold_input.protein_chains:
    for index, template in enumerate(chain.templates or ()):
      pairs = list(template.query_to_template_map.items())
      entry = {
          'name': f'template:{chain.id}:{index + 1}',
          'mmcifPath': '<embedded template>',
          'chains': [{
              'queryChain': chain.id, 'referenceChain': '<infer>',
              'queryIndices': [qi for qi, _ in pairs],
              'referenceIndices': [ri for _, ri in pairs],
              'allowSequenceMismatch': allow_mismatch,
          }],
          '_mmcif': template.mmcif,
      }
      er._validate_manifest({'version': 1, 'references': [
          {key: value for key, value in entry.items() if not key.startswith('_')}
      ]})
      entries.append(entry)
  return entries


def _parse_all(text):
  structure = importlib.import_module('alphafold3.structure')
  return structure.from_mmcif(
      text, fix_mse_residues=True, include_water=False, include_other=True,
      include_bonds=True, model_id=structure.ModelID.FIRST)


def _crosslinked_ligand(text, ligand_chain):
  """Inspect explicit struct_conn links; never infer bonds from distances."""
  mmcif = importlib.import_module('alphafold3.cpp').cif_dict.from_string(text)
  one = mmcif.get('_struct_conn.ptnr1_label_asym_id', [])
  two = mmcif.get('_struct_conn.ptnr2_label_asym_id', [])
  types = mmcif.get('_struct_conn.conn_type_id', [])
  for left, right, kind in zip(one, two, types, strict=True):
    if kind.startswith(('covale', 'disulf', 'modres')) and ligand_chain in (
        left, right):
      return True
  return False


def _map_fixed(entry, example, fold_input, ccd, chemistry, *, require_ligand=True,
               plddt_min=60., diagnostics=None):
  """Validate manifest confidence before ligand skips; apply after validation.

  ``diagnostics`` is an optional output dictionary; the two-array return API is
  unchanged. Embedded templates deliberately retain their historical policy.
  """
  if chemistry is None:
    raise Unscorable('query ligand chemistry unavailable')
  manifest = '_mmcif' not in entry
  if manifest:
    plddt_min = rc.validate_cutoff(plddt_min)
  text = entry.get('_mmcif')
  if text is None:
    text = entry['_path'].read_text(encoding='utf-8')
  parsed = _parse_all(rc.parsing_text(text) if manifest else text)
  residues = list(parsed.iter_residues(include_unresolved=True))
  atoms = list(parsed.iter_atoms())
  protein_chains = {r['chain_id'] for r in residues
                    if r['chain_type'] == er._PROTEIN_CHAIN}
  if '_mmcif' in entry:
    if len(protein_chains) != 1:
      raise Unscorable('template must have exactly one protein chain; use manifest')
    entry = {**entry, 'chains': [
        {**entry['chains'][0], 'referenceChain': next(iter(protein_chains))}]}
  (qchains, qres, qnames, qelements), target_mask, _ = _layout_arrays(example)
  positions = np.zeros((*target_mask.shape, 3), np.float32)
  observed = np.zeros(target_mask.shape, bool)
  target_slots = {(str(qchains.flat[i]), int(qres.flat[i]), str(qnames.flat[i])): i
                  for i in np.flatnonzero(target_mask)}
  source_atoms = {}
  atoms_by_residue = collections.defaultdict(list)
  for atom in atoms:
    key = (atom['chain_id'], atom['res_id'], atom['atom_name'])
    if key in source_atoms:
      raise Unscorable(f'ambiguous reference atom {key}')
    source_atoms[key] = atom
    atoms_by_residue[key[:2]].append(atom)
  query_chains = {chain.id: chain for chain in fold_input.protein_chains}
  mapped_residues = set()
  mapped_targets = []
  for mapping in entry['chains']:
    qid, rid = mapping['queryChain'], mapping['referenceChain']
    sequence = query_chains[qid].sequence
    source_residues = [r for r in residues if r['chain_id'] == rid and
                       r['chain_type'] == er._PROTEIN_CHAIN]
    if not source_residues:
      raise Unscorable(f'reference protein chain {rid!r} not found')
    for qi, rj in zip(mapping['queryIndices'], mapping['referenceIndices'],
                      strict=True):
      if rj >= len(source_residues):
        raise Unscorable('reference residue index out of bounds')
      residue = source_residues[rj]
      key = (rid, residue['res_id'])
      mapped_residues.add(key)
      mapped_targets.append((key, qid, qi + 1))
      letter = er._AMINO_ACIDS.get(residue['res_name'])
      if not mapping.get('allowSequenceMismatch', False) and sequence[qi] != letter:
        raise Unscorable(
            f'sequence mismatch at {qid}[{qi}] / {rid}[{rj}]')
      for atom in atoms_by_residue[(rid, residue['res_id'])]:
        slot = target_slots.get((qid, qi + 1, atom['atom_name']))
        if slot is None:
          continue
        if str(atom['atom_element']).upper() != str(qelements.flat[slot]).upper():
          raise Unscorable('protein reference atom element mismatch')
        xyz = np.asarray([atom['atom_x'], atom['atom_y'], atom['atom_z']], np.float32)
        if not np.isfinite(xyz).all():
          raise Unscorable('nonfinite observed protein reference coordinate')
        positions.reshape(-1, 3)[slot] = xyz
        observed.flat[slot] = True
  # Assess each mapped protein before ligand-specific skippable failures can
  # hide invalid raw confidence. Cache, but do not apply the mask until all
  # coordinates and requested ligand chemistry have been validated.
  if manifest:
    keep, confidence = rc.assess(
        text, parsed, mapped_residues, cutoff=plddt_min,
        where=f'reference {entry["name"]!r}')

  def finish():
    # This runs only after coordinate, sequence and (when requested) whole-
    # ligand chemistry validation. Confidence never repairs invalid geometry.
    protein = np.asarray(example['is_protein'], bool)[:, None]
    ca = np.asarray(qnames) == 'CA'
    coordinate_atoms = int(observed.sum())
    coordinate_protein_atoms = int((observed & protein).sum())
    coordinate_residues = int(np.any(observed & protein & ca, axis=-1).sum())
    record = dict(
        coordinate_heavy_atoms=coordinate_atoms,
        coordinate_protein_atoms=coordinate_protein_atoms,
        coordinate_protein_residues=coordinate_residues)
    if manifest:
      for key, qid, resid in mapped_targets:
        if not keep[key]:
          observed[(qchains == qid) & (qres == resid) & protein] = False
      record['reference_confidence'] = dict(
          confidence, coordinate_coverage=coordinate_residues,
          reliable_coordinate_coverage=int(
              np.any(observed & protein & ca, axis=-1).sum()))
    if diagnostics is not None:
      diagnostics.update(record)
    return positions, observed

  if not require_ligand:
    return finish()
  # Whole nonpolymer chains with one residue are eligible reference ligands.
  candidates = []
  selector = entry.get('referenceLigandChain')
  component_failures = []
  for residue in residues:
    chain = residue['chain_id']
    if residue['chain_type'] in (er._PROTEIN_CHAIN, 'polydeoxyribonucleotide',
                                 'polyribonucleotide'):
      continue
    if selector is not None and chain != selector:
      continue
    if sum(r['chain_id'] == chain for r in residues) != 1:
      continue
    try:
      try:
        names, elements, graph = _ccd_graph(residue['res_name'], ccd)
        route = 'ccd'
      except Unscorable as exc:
        if ccd.get(residue['res_name']) is not None:
          raise
        # Self-contained fallback: synthesize the component's graph from the
        # reference cif itself when the CCD has no such entry (e.g. AF3 output
        # components named LIG_<chain>).
        names, elements, graph, route = _reference_component_graph(
            text, residue['res_name'], chain, residue['res_id'],
            atoms_by_residue)
        logging.info(
            'Reference component %s connectivity synthesized from the '
            'reference cif (%s route).', residue['res_name'], route)
      mappings = _isomorphisms(graph, chemistry['graph'],
                               chemistry['max_symmetries'])
      if not mappings:
        continue
      if _crosslinked_ligand(text, chain):
        raise Unscorable('covalently attached reference ligand unsupported')
      if any((chain, residue['res_id'], name) not in source_atoms for name in names):
        raise Unscorable('reference ligand has missing heavy atoms')
      heavy_atoms = [a for a in atoms_by_residue[(chain, residue['res_id'])]
                     if str(a['atom_element']).upper() not in ('H', 'D')]
      if {a['atom_name'] for a in heavy_atoms} != set(names):
        raise Unscorable('reference ligand differs from its complete CCD graph')
      if any(str(source_atoms[(chain, residue['res_id'], name)]['atom_element'])
             .upper() != element.upper()
             for name, element in zip(names, elements, strict=True)):
        raise Unscorable('reference ligand atom element mismatch')
      candidates.append((chain, residue['res_id'], names, mappings[0]))
    except Unscorable as exc:
      component_failures.append(f'{chain}: {exc}')
  if len(candidates) != 1:
    raise Unscorable(
        f'expected one matching reference ligand, found {len(candidates)}'
        + ('; ' + '; '.join(component_failures) if component_failures else '')
        + ('; use referenceLigandChain' if len(candidates) > 1 else ''))
  chain, resid, names, mapping = candidates[0]
  for query_name, ref_index in zip(chemistry['names'], mapping, strict=True):
    atom = source_atoms[(chain, resid, names[ref_index])]
    slot = target_slots[(chemistry['chain'], 1, query_name)]
    xyz = np.asarray([atom['atom_x'], atom['atom_y'], atom['atom_z']], np.float32)
    if not np.isfinite(xyz).all():
      raise Unscorable('nonfinite observed ligand reference coordinate')
    positions.reshape(-1, 3)[slot] = xyz
    observed.flat[slot] = True
  return finish()


@dataclasses.dataclass
class LigandRepulsionBank:
  positions: np.ndarray
  active: np.ndarray
  residue_mask: np.ndarray
  history_anchor_mask: np.ndarray
  atom_mask: np.ndarray
  context: dict
  names: list[str]
  diagnostics: list[dict]
  metric: str
  softness: float
  external_count: int
  num_samples: int
  num_seeds: int
  history_enabled: bool
  _layout: tuple
  _fit_residues: np.ndarray
  _target_mask: np.ndarray
  _fixed_reasons: list[str | None]
  _next_seed: int = 0
  _scorer: object = None
  history_admission_metric: str = 'ca_rmsd'
  history_admission_restrict: bool = True
  history_admission_cutoff: float = .5
  _history_admission_scorer: object = None

  @classmethod
  def create(cls, example, *, fold_input, ccd, metric, num_seeds, num_samples,
             fit_mask, manifest_path=None, from_templates=False,
             allow_template_sequence_mismatch=False, history_enabled=True,
             ligand_chain=None, max_symmetries=4096, softness=.1,
             history_admission_metric='ca_rmsd',
             history_admission_restrict=True, history_admission_cutoff=.5,
             plddt_min=60.):
    metric = canonical_metric(metric)
    if metric == 'ca_rmsd':
      raise ValueError('Use the legacy bank for ca_rmsd.')
    if (type(num_seeds) is not int or type(num_samples) is not int
        or num_seeds < 1 or num_samples < 1):
      raise ValueError('num_seeds and num_samples must be positive integers.')
    if not np.isfinite(softness) or softness <= 0:
      raise ValueError('LDDT softness must be finite and positive.')
    if manifest_path is not None:
      plddt_min = rc.validate_cutoff(plddt_min)
    context, chemistry, query_reason = make_context(
        example, fold_input, ccd, fit_mask, ligand_chain=ligand_chain,
        max_symmetries=max_symmetries)
    entries = _read_manifest(manifest_path) if manifest_path is not None else []
    if from_templates:
      entries.extend(_template_entries(fold_input, allow_template_sequence_mismatch))
    names = [entry['name'] for entry in entries]
    if len(names) != len(set(names)):
      raise ValueError('Fixed reference names overlap between sources.')
    query_chains = {c.id: c for c in fold_input.protein_chains}
    for entry in entries:
      for mapping in entry['chains']:
        chain = query_chains.get(mapping['queryChain'])
        if chain is None or any(
            i >= len(chain.sequence) for i in mapping['queryIndices']):
          raise ValueError('Manifest/template query protein mapping out of bounds.')
    mask = np.asarray(example['pred_dense_atom_mask'], bool)
    capacity = len(entries) + (num_samples * (num_seeds - 1)
                               if history_enabled else 0)
    bank = cls(
        positions=np.zeros((capacity, *mask.shape, 3), np.float32),
        active=np.zeros(capacity, bool),
        residue_mask=np.zeros((capacity, mask.shape[0]), bool),
        history_anchor_mask=np.zeros(capacity, bool),
        atom_mask=np.zeros((capacity, *mask.shape), bool),
        context=context, names=names + ['unused_history'] * (capacity-len(entries)),
        diagnostics=[], metric=metric, softness=softness, external_count=len(entries),
        num_samples=num_samples, num_seeds=num_seeds, history_enabled=history_enabled,
        _layout=_layout_signature(example),
        _fit_residues=np.any(np.asarray(fit_mask, bool) & mask
                            & np.asarray(example['is_protein'], bool)[:, None]
                            & (np.asarray(example['token_atoms_layout'].item()
                                          .atom_name) == 'CA'),
                            axis=-1),
        _target_mask=mask.copy(), _fixed_reasons=[None] * len(entries),
    )
    ha.configure(bank, history_admission_metric, history_admission_restrict,
                 history_admission_cutoff)
    if capacity > len(entries):
      bank.history_anchor_mask[len(entries):len(entries)+num_samples] = True
    if query_reason:
      bank.diagnostics.append(dict(event='query_skip', metric=metric,
                                   reason=query_reason))
      logging.warning('Ligand metric query skipped: %s', query_reason)
    layout = example['token_atoms_layout'].item()
    for index, entry in enumerate(entries):
      record = dict(
          event='reference_load', reference=entry['name'], metric=metric,
          reference_origin='template' if '_mmcif' in entry else 'manifest')
      try:
        if query_reason:
          raise Unscorable(query_reason)
        xyz, observed = _map_fixed(
            entry, example, fold_input, ccd, chemistry,
            plddt_min=plddt_min, diagnostics=record)
        evaluated = bank._score(xyz, xyz, observed)
        if not bool(evaluated['valid']):
          raise Unscorable(lm.reason_name(evaluated['reason_code']))
        bank.positions[index] = xyz
        bank.atom_mask[index] = observed
        bank.residue_mask[index] = np.any(
            observed & (np.asarray(layout.atom_name) == 'CA')
            & np.asarray(example['is_protein'], bool)[:, None], axis=-1)
        bank.active[index] = True
        record.update(status='usable', observed_heavy_atoms=int(observed.sum()))
      except rc.ReferenceConfidenceError:
        raise
      except (Unscorable, ValueError, OSError, RuntimeError) as exc:
        bank._fixed_reasons[index] = str(exc)
        record.update(status='skipped', reason=str(exc))
        logging.warning('Ligand reference %s skipped: %s', entry['name'], exc)
      bank.diagnostics.append(record)
    return bank

  def _score(self, model, reference, observed):
    if self._scorer is None:
      import jax
      self._scorer = jax.jit(lambda m, r, o: lm.score(
          m, r, o, self.context, self.metric, self.softness))
    evaluated = {key: np.asarray(value) for key, value in
                 self._scorer(model, reference, observed).items()}
    if bool(evaluated['valid']) and not all(np.isfinite(evaluated[key])
        for key in ('exact_score', 'smooth_score')):
      raise Unscorable('nonfinite metric score')
    return evaluated

  def validate_layout(self, example):
    if any(not np.array_equal(before, after) for before, after in zip(
        self._layout, _layout_signature(example),
        strict=True)):
      raise ValueError('Target atom layout changed between seeds.')

  def diagnose_seed(self, result, seed):
    """Scores before history insertion; no duplicate addition to diagnostics."""
    samples = np.asarray(result['diffusion_samples']['atom_positions'], np.float32)
    if samples.shape != (self.num_samples, *self.positions.shape[1:]):
      raise ValueError('Prediction sample shape does not match the reference bank.')
    runtime = result['diffusion_samples'].get('repulsion_reason_counts')
    runtime = None if runtime is None else np.asarray(runtime)
    if runtime is not None and (
        runtime.shape != (self.num_samples, len(self.names), len(lm.ReasonCode))
        or not np.issubdtype(runtime.dtype, np.integer) or np.any(runtime < 0)):
      raise ValueError('Diffusion reason counts must be nonnegative integers '
                       'with shape [sample,reference,reason_code].')
    records = []
    for sample_index, sample in enumerate(samples):
      for index, name in enumerate(self.names):
        if index >= self.external_count and not self.active[index]:
          continue
        record = dict(
            event='reference_score', seed=int(seed), sample=sample_index,
            reference=name, metric=self.metric, mapping='declared_protein_atom_names',
            status='skipped', exact_score=None, guidance_score=None)
        if self.active[index]:
          try:
            evaluated = self._score(
                sample, self.positions[index], self.atom_mask[index])
            if bool(evaluated['valid']):
              record.update(status='scored',
                            exact_score=float(evaluated['exact_score']),
                            guidance_score=float(evaluated['smooth_score']))
            else:
              record['reason'] = lm.reason_name(evaluated['reason_code'])
            record['coverage'] = {
                key: int(value) for key, value in evaluated.items()
                if key not in ('exact_score', 'smooth_score', 'min_msd', 'valid',
                                'reason_code')}
          except (ValueError, RuntimeError) as exc:
            record['reason'] = f'scoring failed: {exc}'
        else:
          record['reason'] = self._fixed_reasons[index] or 'inactive'
        if runtime is not None:
          record['diffusion_step_counts_scope'] = (
              'structural_score_validity_not_force_application')
          record['diffusion_step_counts'] = {
              lm.reason_name(code): int(count) for code, count in
              enumerate(runtime[sample_index, index]) if count}
        records.append(record)
    return records

  def add_seed(self, result, history_plddt_mask, *, seed=None):
    index = self._next_seed
    if index >= self.num_seeds:
      raise ValueError('More prediction seeds supplied than configured.')
    if not self.history_enabled or index == self.num_seeds - 1:
      self._next_seed += 1
      return
    samples = np.asarray(result['diffusion_samples']['atom_positions'], np.float32)
    if samples.shape != (self.num_samples, *self.positions.shape[1:]):
      raise ValueError('Prediction sample shape does not match the reference bank.')
    confidence = np.asarray(history_plddt_mask, bool)
    if confidence.shape != self._fit_residues.shape:
      raise ValueError('History pLDDT mask has the wrong shape.')
    admission = np.asarray(result['diffusion_samples']['bias_mask'], bool)
    if admission.shape != (self.num_samples,):
      raise ValueError('History admission mask has the wrong shape.')
    self._next_seed += 1
    history_residues = confidence & self._fit_residues
    ca_usable = np.count_nonzero(history_residues) >= 3
    # Confidence filters proteins only.  Do not erase ligand force/coordinates.
    protein_flat_mask = np.zeros(self._target_mask.size, bool)
    protein_flat_mask[self.context['protein_indices']] = True
    protein_mask = protein_flat_mask.reshape(self._target_mask.shape)
    observed = self._target_mask & (~protein_mask | history_residues[:, None])
    for sample_index, sample in enumerate(samples):
      slot = self.external_count + index * self.num_samples + sample_index
      self.names[slot] = f'history:seed-{seed if seed is not None else index}:sample-{sample_index}'
      reason = None
      admission_details = ha.record_base(self)
      if not ca_usable:
        reason = 'insufficient_confident_history_CA_residues'
      elif (self.history_admission_metric == 'ca_rmsd' and index > 0
            and self.history_admission_restrict and not admission[sample_index]):
        _, reason, admission_details = ha.decide(
            self, sample, seed_index=index, legacy_admitted=False)
      elif not np.isfinite(sample[self._target_mask]).all():
        reason = 'nonfinite_history_coordinates'
      else:
        try:
          evaluated = self._score(sample, sample, observed)
          if not bool(evaluated['valid']):
            reason = lm.reason_name(evaluated['reason_code'])
        except (ValueError, RuntimeError) as exc:
          reason = f'scoring failed: {exc}'
      if reason is None:
        _, reason, admission_details = ha.decide(
            self, sample, seed_index=index,
            legacy_admitted=bool(admission[sample_index]))
      if reason is None:
        self.positions[slot] = np.where(np.isfinite(sample), sample, 0)
        self.atom_mask[slot] = observed & np.all(np.isfinite(sample), axis=-1)
        self.residue_mask[slot] = history_residues
        self.active[slot] = True
      self.diagnostics.append(dict(
          event='history_admission', seed=int(seed if seed is not None else index),
          sample=sample_index, reference=self.names[slot], metric=self.metric,
          status='admitted' if reason is None else 'skipped', reason=reason,
          **admission_details))
