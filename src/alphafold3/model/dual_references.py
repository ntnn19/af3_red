"""Host-side, fixed attraction and repulsion reference sets.

Chemistry, mapping, admission and structural scores belong to the v7 banks.
This module only assigns roles, fixes pre-sampling normalization and packages
their arrays. It never loads templates, admits history or infers whether a
structurally valid reference actually exerted a diffusion-time force.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import logging
from pathlib import Path
from typing import ClassVar

import numpy as np

from alphafold3.model import external_references
from alphafold3.model import ligand_references
from alphafold3.model import pocket_references
from alphafold3.model import reference_confidence
from alphafold3.model import repulsion_bank


def _scalar(value, name, *, allow_zero=False):
  array = np.asarray(value)
  if (array.ndim or array.dtype.kind not in 'iuf'
      or not np.isfinite(array)
      or (array < 0 if allow_zero else array <= 0)):
    qualifier = 'nonnegative' if allow_zero else 'positive'
    raise ValueError(f'{name} must be a finite {qualifier} scalar.')
  return float(array)


@dataclasses.dataclass
class DualReferenceBank:
  """Two independent fixed banks in ``(attract, repel)`` order.

  ``banks`` contains the underlying banks (or None); names are role-prefixed
  and every load/score diagnostic has a ``role``. ``diagnostics`` retains load
  and overlap records, including skipped references. Returned score records
  are not appended to it.

  ``diffusion_samples.repulsion_reason_counts`` arrays from a legacy/new
  sampler are deliberately ignored. To attribute counts, supply a mapping
  under ``repulsion_reason_counts_by_role`` with attract/repel keys, or supply
  that mapping as ``repulsion_reason_counts`` itself. Missing roles receive no
  counts. These counts describe structural validity, not applied force.
  """

  roles: ClassVar[tuple[str, str]] = ('attract', 'repel')
  banks: tuple
  metric: str
  normalization: str
  configured_weights: tuple[float, float]
  weights: tuple[float, float]
  sigmas: tuple[float, float]
  normalization_counts: tuple[int, int]
  diagnostics: list[dict]

  @property
  def attract(self):
    return self.banks[0]

  @property
  def repel(self):
    return self.banks[1]

  @property
  def names(self):
    return {
        role: tuple(bank.names) if bank is not None else ()
        for role, bank in zip(self.roles, self.banks, strict=True)
    }

  @classmethod
  def create(
      cls, example, *, fold_input, ccd, metric, num_seeds, num_samples,
      fit_mask, attract_manifest=None, repel_manifest=None,
      attract_weight=100., repel_weight=100., attract_sigma=2., repel_sigma=2.,
      normalization='mean', pocket_enabled=False, ligand_chain=None,
      max_symmetries=4096, softness=.1, source='reference', radius=6.,
      falloff=4., plddt_min=60.,
  ):
    if attract_manifest is None and repel_manifest is None:
      raise ValueError('At least one attraction or repulsion manifest is required.')
    plddt_min = reference_confidence.validate_cutoff(plddt_min)
    if normalization not in ('sum', 'mean'):
      raise ValueError('normalization must be sum or mean.')
    if not isinstance(pocket_enabled, (bool, np.bool_)):
      raise ValueError('pocket_enabled must be boolean.')
    if (type(num_seeds) is not int or type(num_samples) is not int
        or num_seeds < 1 or num_samples < 1):
      raise ValueError('num_seeds and num_samples must be positive integers.')
    metric = ligand_references.canonical_metric(metric)
    configured_weights = (
        _scalar(attract_weight, 'attract_weight', allow_zero=True),
        _scalar(repel_weight, 'repel_weight', allow_zero=True))
    sigmas = (_scalar(attract_sigma, 'attract_sigma'),
              _scalar(repel_sigma, 'repel_sigma'))
    target_mask = np.asarray(example['pred_dense_atom_mask'], bool)
    if np.asarray(fit_mask).shape != target_mask.shape:
      raise ValueError('fit_mask must have shape [T,A] matching the target.')
    for role, manifest in zip(
        cls.roles, (attract_manifest, repel_manifest), strict=True):
      if manifest is not None and (
          not isinstance(manifest, (str, Path)) or not str(manifest).strip()):
        raise ValueError(f'{role} manifest must be a nonempty reference path.')
    banks, diagnostics, counts = [], [], []
    for role, manifest in zip(
        cls.roles, (attract_manifest, repel_manifest), strict=True):
      if manifest is None:
        banks.append(None)
        counts.append(0)
        continue
      common = dict(
          num_seeds=num_seeds, num_samples=num_samples, fit_mask=fit_mask,
          history_enabled=False)
      try:
        if pocket_enabled or metric != 'ca_rmsd':
          factory = (pocket_references.PocketRepulsionBank if pocket_enabled
                     else ligand_references.LigandRepulsionBank)
          options = dict(
              fold_input=fold_input, ccd=ccd, metric=metric,
              manifest_path=manifest, from_templates=False,
              ligand_chain=ligand_chain, max_symmetries=max_symmetries,
              softness=softness, plddt_min=plddt_min, **common)
          if pocket_enabled:
            options.update(source=source, radius=radius, falloff=falloff)
          bank = factory.create(example, **options)
        else:
          external = external_references.load_external_references(
              manifest, example, fold_input, plddt_min=plddt_min)
          bank = repulsion_bank.RepulsionBank.create(
              example, external=external, **common)
          bank.names = list(external.names)
          bank.metric = metric
          confidence = {row['name']: row for row in external.diagnostics}
          bank.diagnostics = [
              dict(event='reference_load', reference=name, status='usable',
                   metric=metric, reference_origin='manifest',
                   **(dict(reference_confidence=confidence[name])
                      if name in confidence else {}))
              for name in external.names]
      except reference_confidence.ReferenceConfidenceError as exc:
        raise reference_confidence.ReferenceConfidenceError(
            f'{role} manifest {str(manifest)!r}: {exc}') from exc
      except (ValueError, OSError) as exc:
        raise ValueError(f'{role} manifest {str(manifest)!r}: {exc}') from exc
      count = int(np.count_nonzero(bank.active))
      if not count:
        details = '; '.join(
            f"{row.get('reference', role)}: {row.get('reason', 'inactive')}"
            for row in bank.diagnostics if row.get('status') == 'skipped'
            or row.get('event') == 'query_skip')
        raise ValueError(
            f'{role} manifest requires at least one usable active reference'
            + (f': {details}' if details else '.'))
      bank.role = role
      name_map = {name: f'{role}:{name}' for name in bank.names}
      bank.names = [name_map[name] for name in bank.names]
      bank.diagnostics = [
          dict(row, role=role, **(
              dict(reference=name_map[row['reference']],
                   reference_name=row['reference'])
              if 'reference' in row else {}))
          for row in bank.diagnostics]
      diagnostics.extend(bank.diagnostics)
      banks.append(bank)
      counts.append(count)
    weights = tuple(
        (weight / count if normalization == 'mean' else weight)
        if count else 0.
        for weight, count in zip(configured_weights, counts, strict=True))
    dual = cls(
        banks=tuple(banks), metric=metric, normalization=normalization,
        configured_weights=configured_weights, weights=weights, sigmas=sigmas,
        normalization_counts=tuple(counts), diagnostics=diagnostics)
    dual._warn_overlaps(example)
    return dual

  def _warn_overlaps(self, example):
    """Compare only observed coordinates; padding is not a mapped reference."""
    ca = (
        (np.asarray(example['token_atoms_layout'].item().atom_name) == 'CA')
        & np.asarray(example['pred_dense_atom_mask'], bool)
        & np.asarray(example['is_protein'], bool)[:, None])
    seen = []
    for role, bank in zip(self.roles, self.banks, strict=True):
      if bank is None:
        continue
      for index in np.flatnonzero(bank.active):
        mask = (bank.atom_mask[index] if hasattr(bank, 'atom_mask')
                else ca & bank.residue_mask[index, :, None])
        residues = bank.residue_mask[index]
        xyz = bank.positions[index][mask]
        name = bank.names[index]
        for other_role, other_name, other_mask, other_residues, other_xyz in seen:
          if (np.array_equal(mask, other_mask)
              and np.array_equal(residues, other_residues)
              and np.array_equal(xyz, other_xyz)):
            logging.warning(
                'Identical mapped references %s and %s; retaining both '
                '(within/cross-bank overlap, no deduplication).', other_name, name)
            self.diagnostics.append(dict(
                event='reference_overlap', role=role, reference=name,
                other_role=other_role, other_reference=other_name,
                status='warning', reason='identical_mapped_reference'))
        seen.append((role, name, mask, residues, xyz))

  def payload(self):
    """Return array-only sampler data; scalar weights remain host floats.

    Counts used for mean normalization were fixed at creation, not recomputed
    from per-step validity, the number of samples or pocket residue weights.
    """
    return tuple(
        None if bank is None else dict(
            positions=bank.positions, active=bank.active,
            residue_mask=bank.residue_mask,
            atom_mask=getattr(bank, 'atom_mask', None),
            context=getattr(bank, 'context', None),
            reference_weights=getattr(bank, 'reference_weights', None),
            weight=weight, sigma=sigma)
        for bank, weight, sigma in zip(
            self.banks, self.weights, self.sigmas, strict=True))

  def validate_layout(self, example):
    for bank in self.banks:
      if bank is not None:
        bank.validate_layout(example)

  def diagnose_seed(self, result, seed):
    """Read-only final-structure scores, or availability for the legacy CA bank."""
    records = []
    for role, bank in zip(self.roles, self.banks, strict=True):
      if bank is None:
        continue
      if not hasattr(bank, 'diagnose_seed'):
        records.extend(dict(
            event='reference_availability', seed=int(seed), role=role,
            reference=name, metric=self.metric,
            status='available' if bank.active[index] else 'inactive',
            evaluation_scope='bank_availability_not_force_application')
                       for index, name in enumerate(bank.names))
        continue
      diffusion = dict(result['diffusion_samples'])
      legacy = diffusion.pop('repulsion_reason_counts', None)
      per_role = diffusion.pop('repulsion_reason_counts_by_role', None)
      if per_role is None and isinstance(legacy, collections.abc.Mapping):
        per_role = legacy
      if per_role is not None:
        if (not isinstance(per_role, collections.abc.Mapping)
            or set(per_role) - set(self.roles)):
          raise ValueError('Per-role reason counts must map attract/repel to arrays.')
        if per_role.get(role) is not None:
          diffusion['repulsion_reason_counts'] = per_role[role]
      delegated = dict(result, diffusion_samples=diffusion)
      records.extend(
          dict(row, role=role, evaluation_scope=row.get(
              'evaluation_scope', 'final_sample_structure_not_diffusion_time_force'))
          for row in bank.diagnose_seed(delegated, seed))
    return records

  def state_diagnostic(self, seed, phase):
    """Availability and fixed normalization counts, never force application."""
    counts, roles, effective = {}, {}, {}
    for index, (role, bank) in enumerate(zip(self.roles, self.banks, strict=True)):
      count = 0 if bank is None else int(np.count_nonzero(bank.active))
      counts[role] = count
      effective[role] = self.weights[index]
      roles[role] = dict(
          role=role, present=bank is not None,
          capacity=0 if bank is None else len(bank.active),
          active_references=count,
          normalization_count=self.normalization_counts[index],
          configured_weight=self.configured_weights[index],
          effective_weight=self.weights[index], sigma=self.sigmas[index])
    return dict(
        event='dual_bank_state', seed=int(seed), phase=phase, metric=self.metric,
        normalization=self.normalization, counts=counts, roles=roles,
        normalization_counts=dict(zip(
            self.roles, self.normalization_counts, strict=True)),
        effective_weights=effective, history_enabled=False,
        evaluation_scope='bank_availability_not_force_application')
