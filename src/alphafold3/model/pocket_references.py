"""Host-only pocket banks; structural diagnostics are not diffusion forces.

Manifest protein/whole-ligand correspondence is delegated to ligand_references.
Only noisy-region CA guidance permits apo fixed references. All modes still
require a chemically supported, unambiguous whole *query* ligand. Completed
history may additionally require standard BiSyRMSD containment; that score is
distinct from the pocket potential's scaffold-aligned internal distance.
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np

from alphafold3.model import history_admission as ha
from alphafold3.model import ligand_metrics as lm
from alphafold3.model import ligand_references as lr
from alphafold3.model import pocket_bias as pb


_GUIDANCE_NAMES = {
    'ca_rmsd': 'ca_weighted_rmsd',
    'bisymrmsd': 'scaffold_aligned_ligand_rmsd',
    'lddt_pli': 'pocket_weighted_smooth_lddt_pli',
}
_SCORE_FIELDS = frozenset((
    'exact_score', 'smooth_score', 'min_msd', 'valid', 'reason_code'))


def _positive_scalar(value, name, *, zero=False):
  """Reject nonscalar, bool and nonfinite host configuration before tracing."""
  array = np.asarray(value)
  if (array.ndim or array.dtype.kind not in 'iuf' or
      not np.isfinite(array) or (array < 0 if zero else array <= 0)):
    qualifier = 'nonnegative' if zero else 'positive'
    raise ValueError(f'{name} must be a finite {qualifier} scalar.')
  return float(array)


def _checked(evaluated):
  evaluated = {key: np.asarray(value) for key, value in evaluated.items()}
  if bool(evaluated['valid']) and not all(
      np.isfinite(evaluated[key]).all() for key in _SCORE_FIELDS
      if key not in ('valid', 'reason_code')):
    raise lr.Unscorable('nonfinite metric score')
  return evaluated


def _score_record(evaluated):
  valid = bool(evaluated['valid'])
  return dict(
      status='scored' if valid else 'skipped',
      reason=None if valid else lm.reason_name(evaluated['reason_code']),
      exact_score=float(evaluated['exact_score']) if valid else None,
      smooth_score=float(evaluated['smooth_score']) if valid else None,
      coverage={key: int(value) for key, value in evaluated.items()
                if key not in _SCORE_FIELDS})


@dataclasses.dataclass
class PocketRepulsionBank(lr.LigandRepulsionBank):
  """Fixed manifest/template and completed-past-seed pocket references.

  Arrays match LigandRepulsionBank, with additional float32 weights [K,T].
  Call diagnose_seed BEFORE add_seed, exactly once per completed seed. The
  first-seed anchors are frozen. CA-compatible admission uses the sampler flag;
  BiSyRMSD admission scores completed models without that CA restriction.
  No prediction conditioning or current-sample force is modified.
  Without a manifest, history may bootstrap an initially inactive bank; pocket
  source remains independent of where the repulsion conformations came from.
  """
  reference_weights: np.ndarray | None = None
  source: str = 'reference'
  radius: float = 6.
  falloff: float = 4.
  _metadata: list = dataclasses.field(default_factory=list)
  _guidance_scorer: object = None
  _weight_scorer: object = None
  _manifest_supplied: bool = False
  _templates_enabled: bool = False

  @classmethod
  def create(cls, example, *, fold_input, ccd, metric, num_seeds, num_samples,
             fit_mask, manifest_path=None, from_templates=False,
             allow_template_sequence_mismatch=False, history_enabled=True,
             ligand_chain=None, max_symmetries=4096, softness=.1,
             source='reference', radius=6., falloff=4.,
             history_admission_metric='ca_rmsd',
             history_admission_restrict=True, history_admission_cutoff=.5,
             plddt_min=60.):
    metric = lr.canonical_metric(metric)
    if source not in ('reference', 'noisy', 'combined'):
      raise ValueError('source must be reference, noisy, or combined.')
    if (type(num_seeds) is not int or type(num_samples) is not int
        or num_seeds < 1 or num_samples < 1):
      raise ValueError('num_seeds and num_samples must be positive integers.')
    for name, flag in (
        ('from_templates', from_templates), ('history_enabled', history_enabled),
        ('allow_template_sequence_mismatch', allow_template_sequence_mismatch)):
      if not isinstance(flag, (bool, np.bool_)):
        raise ValueError(f'{name} must be boolean.')
    softness = _positive_scalar(softness, 'softness')
    radius = _positive_scalar(radius, 'radius', zero=True)
    falloff = _positive_scalar(falloff, 'falloff')
    if manifest_path is not None:
      plddt_min = lr.rc.validate_cutoff(plddt_min)
    if manifest_path is None:
      if not history_enabled:
        raise ValueError('Pocket guidance requires a reference manifest path '
                         'when history is disabled.')
    elif (not isinstance(manifest_path, (str, Path))
          or not str(manifest_path).strip()):
      raise ValueError('Pocket guidance requires a nonempty reference manifest path.')
    context, chemistry, query_reason = lr.make_context(
        example, fold_input, ccd, fit_mask, ligand_chain=ligand_chain,
        max_symmetries=max_symmetries)
    if query_reason or not bool(context['supported']):
      raise ValueError(
          'Pocket guidance requires a supported query ligand: '
          + (query_reason or 'unsupported query ligand'))
    entries = [] if manifest_path is None else lr._read_manifest(manifest_path)
    manifest_count = len(entries)
    if from_templates:
      entries.extend(lr._template_entries(
          fold_input, allow_template_sequence_mismatch))
    names = [entry['name'] for entry in entries]
    if len(names) != len(set(names)):
      raise ValueError('Fixed reference names overlap between sources.')
    query_chains = {chain.id: chain for chain in fold_input.protein_chains}
    for entry in entries:
      for mapping in entry['chains']:
        chain = query_chains.get(mapping['queryChain'])
        if chain is None or any(
            i >= len(chain.sequence) for i in mapping['queryIndices']):
          raise ValueError('Manifest/template query protein mapping out of bounds.')
    mask = np.asarray(example['pred_dense_atom_mask'], bool)
    layout = example['token_atoms_layout'].item()
    is_protein = np.asarray(example['is_protein'], bool)
    capacity = len(entries) + (
        num_samples * (num_seeds - 1) if history_enabled else 0)
    bank = cls(
        positions=np.zeros((capacity, *mask.shape, 3), np.float32),
        active=np.zeros(capacity, bool),
        residue_mask=np.zeros((capacity, mask.shape[0]), bool),
        history_anchor_mask=np.zeros(capacity, bool),
        atom_mask=np.zeros((capacity, *mask.shape), bool),
        context=context, names=names + ['unused_history'] * (capacity-len(entries)),
        diagnostics=[], metric=metric, softness=softness,
        external_count=len(entries), num_samples=num_samples, num_seeds=num_seeds,
        history_enabled=bool(history_enabled), _layout=lr._layout_signature(example),
        _fit_residues=np.any(
            np.asarray(fit_mask, bool) & mask & is_protein[:, None]
            & (np.asarray(layout.atom_name) == 'CA'), axis=-1),
        _target_mask=mask.copy(), _fixed_reasons=[None] * len(entries),
        reference_weights=np.zeros((capacity, mask.shape[0]), np.float32),
        source=source, radius=radius, falloff=falloff,
        _metadata=[{} for _ in range(capacity)],
        _manifest_supplied=manifest_path is not None,
        _templates_enabled=bool(from_templates))
    ha.configure(bank, history_admission_metric, history_admission_restrict,
                 history_admission_cutoff)
    if capacity > len(entries):
      bank.history_anchor_mask[len(entries):len(entries)+num_samples] = True
    require_ligand = not (source == 'noisy' and metric == 'ca_rmsd')
    for index, entry in enumerate(entries):
      selector = entry.get('referenceLigandChain')
      metadata = dict(
          reference_origin='manifest' if index < manifest_count else 'template',
          reference_path=(str(entry['_path'].resolve()) if '_path' in entry
                          else '<embedded template>'),
          protein_mapping=[dict(mapping) for mapping in entry['chains']],
          query_ligand_chain=chemistry['chain'],
          reference_ligand_selector=selector,
          # The legacy mapper does not return a resolved automatic chain.
          reference_ligand_chain=selector if require_ligand else None,
          ligand_resolution=('explicit_selector' if selector is not None
                             else 'auto_unique_match') if require_ligand
                            else 'not_loaded_noisy_ca_apo_supported')
      bank._metadata[index] = metadata
      record = dict(
          event='reference_load', reference=entry['name'], metric=metric,
          source=source, radius=radius, falloff=falloff,
          guidance_name=_GUIDANCE_NAMES[metric], **metadata)
      try:
        xyz, observed = lr._map_fixed(
            entry, example, fold_input, ccd, chemistry,
            require_ligand=require_ligand, plddt_min=plddt_min,
            diagnostics=record)
        metadata.update({
            key: record[key] for key in (
                'reference_confidence', 'coordinate_heavy_atoms',
                'coordinate_protein_atoms', 'coordinate_protein_residues')
            if key in record})
        weights, evaluated = bank._admission(xyz, observed)
        bank.positions[index] = xyz
        bank.atom_mask[index] = observed
        bank.residue_mask[index] = np.any(
            observed & (np.asarray(layout.atom_name) == 'CA')
            & is_protein[:, None], axis=-1)
        bank.reference_weights[index] = weights
        bank.active[index] = True
        record.update(
            status='usable', observed_heavy_atoms=int(observed.sum()),
            protein_coverage=bank._coverage(observed),
            cached_weights=bank._weight_summary(weights),
            admission_guidance=_score_record(evaluated))
      except lr.rc.ReferenceConfidenceError:
        raise
      except (ValueError, OSError, RuntimeError) as exc:
        bank._fixed_reasons[index] = str(exc)
        record.update(status='skipped', reason=str(exc))
        logging.warning('Pocket reference %s skipped: %s', entry['name'], exc)
      bank.diagnostics.append(record)
    if manifest_path is not None and not bank.active[:manifest_count].any():
      details = '; '.join(
          f'{names[i]}: {bank._fixed_reasons[i]}' for i in range(manifest_count))
      raise ValueError('Pocket guidance requires at least one usable manifest '
                       'reference' + (f': {details}' if details else '.'))
    if history_enabled and num_seeds == 1 and not bank.active.any():
      logging.warning(
          'Single-seed pocket run has no history guidance: no completed earlier '
          'seed can supply a reference; the bank remains empty.')
    return bank

  def state_diagnostic(self, seed, *, phase):
    """Report available references, never infer diffusion-time force application."""
    fixed = int(np.count_nonzero(self.active[:self.external_count]))
    history = int(np.count_nonzero(self.active[self.external_count:]))
    history_capacity = len(self.active) - self.external_count
    sources = (
        (['manifest'] if self._manifest_supplied else [])
        + (['template'] if self._templates_enabled else [])
        + (['history'] if self.history_enabled else []))
    if fixed + history:
      state = 'ready'
    elif not history_capacity:
      state = 'no_history_capacity'
    elif self._next_seed == 0:
      state = 'awaiting_completed_seed'
    else:
      state = 'no_eligible_references'
    return dict(
        event='bank_state', seed=int(seed), phase=phase,
        metric=self.metric, source=self.source, bank_sources=sources,
        history_enabled=self.history_enabled, capacity=len(self.active),
        history_capacity=history_capacity, active_fixed_references=fixed,
        active_history_references=history, active_references=fixed + history,
        empty=not (fixed + history), bootstrap_state=state,
        evaluation_scope='bank_availability_not_force_application')

  def _weights(self, positions, observed):
    if self._weight_scorer is None:
      import jax
      self._weight_scorer = jax.jit(lambda xyz, mask: (
          pb.pocket_weights(xyz, mask, self.context, self.radius, self.falloff),
          lm._prepare(xyz, xyz, mask, self.context)[6]))
    weights, reason = self._weight_scorer(positions, observed)
    return np.asarray(weights, np.float32), np.asarray(reason)

  def _guidance_score(self, model, reference, observed, weights):
    if self._guidance_scorer is None:
      import jax
      self._guidance_scorer = jax.jit(lambda m, r, o, w: pb.score(
          m, r, o, self.context, self.metric, w, self.softness))
    return _checked(self._guidance_scorer(model, reference, observed, weights))

  def _score(self, model, reference, observed):
    """Raw diagnostics: unchanged official ligand scores; uniform aligned CA."""
    if self.metric == 'ca_rmsd':
      return self._guidance_score(
          model, reference, observed, np.ones(model.shape[0], np.float32))
    return super()._score(model, reference, observed)

  def _protein_coverage(self, observed):
    selected = np.zeros(self._target_mask.size, bool)
    indices = self.context['protein_indices']
    selected[indices] = np.asarray(observed).ravel()[indices]
    return selected.reshape(self._target_mask.shape)

  def _coverage(self, observed):
    selected = self._protein_coverage(observed)
    return dict(atoms=int(selected.sum()),
                residues=self._query_residues(np.any(selected, axis=-1)))

  def _query_residues(self, tokens):
    chains, residues = self._layout[:2]
    mapped = self._protein_coverage_from_context()
    records = set()
    for token in np.flatnonzero(tokens):
      for atom in np.flatnonzero(mapped[token]):
        records.add((str(chains[token, atom]), int(residues[token, atom])))
    return [dict(chain=chain, residue_id=residue) for chain, residue in sorted(records)]

  def _protein_coverage_from_context(self):
    selected = np.zeros(self._target_mask.size, bool)
    selected[self.context['protein_indices']] = True
    return selected.reshape(self._target_mask.shape)

  def _weight_summary(self, weights):
    weights = np.asarray(weights)
    positive = weights > 0
    return dict(
        count=int(positive.sum()), sum=float(weights.sum(dtype=np.float64)),
        min=float(weights.min()) if weights.size else 0.,
        max=float(weights.max()) if weights.size else 0.,
        positive_min=float(weights[positive].min()) if positive.any() else 0.,
        query_residues=self._query_residues(positive))

  def _admission(self, sample, observed, *, weight_mask=None):
    if not np.isfinite(sample).all():
      raise lr.Unscorable('nonfinite reference coordinates')
    weights, _ = self._weights(
        sample, observed if weight_mask is None else weight_mask)
    if not np.all(np.isfinite(weights) & (weights >= 0) & (weights <= 1)):
      raise lr.Unscorable('invalid cached pocket weights')
    # Noisy-source admission validates chemistry/scaffold/contact support,
    # not a cached reference region. A future current ligand supplies that
    # region even when a very narrow reference Gaussian underflows to zero.
    score_weights = (np.ones(sample.shape[0], np.float32)
                     if self.source == 'noisy'
                     else weights)
    if self.source in ('reference', 'combined') and not np.any(weights > 0):
      raise lr.Unscorable('no positive cached pocket weights')
    evaluated = self._guidance_score(sample, sample, observed, score_weights)
    if not bool(evaluated['valid']):
      raise lr.Unscorable(lm.reason_name(evaluated['reason_code']))
    return weights, evaluated

  def _samples(self, result):
    samples = np.asarray(result['diffusion_samples']['atom_positions'], np.float32)
    if samples.shape != (self.num_samples, *self.positions.shape[1:]):
      raise ValueError('Prediction sample shape does not match the reference bank.')
    return samples

  def diagnose_seed(self, result, seed):
    """Evaluate final structures against already admitted references, read-only."""
    samples = self._samples(result)
    runtime = result['diffusion_samples'].get('repulsion_reason_counts')
    runtime = None if runtime is None else np.asarray(runtime)
    if runtime is not None and (
        runtime.shape != (self.num_samples, len(self.names), len(lm.ReasonCode))
        or not np.issubdtype(runtime.dtype, np.integer) or np.any(runtime < 0)):
      raise ValueError('Diffusion reason counts must be nonnegative integers '
                       'with shape [sample,reference,reason_code].')
    records = []
    for sample_index, sample in enumerate(samples):
      if self.source in ('noisy', 'combined'):
        current, current_reason = self._weights(sample, self._target_mask)
      else:
        current, current_reason = np.zeros(sample.shape[0], np.float32), 0
      for index, name in enumerate(self.names):
        if index >= self.external_count and not self.active[index]:
          continue
        record = dict(
            event='reference_score', seed=int(seed), sample=sample_index,
            reference=name, metric=self.metric, source=self.source,
            radius=self.radius, falloff=self.falloff,
            mapping='declared_protein_atom_names',
            guidance_name=_GUIDANCE_NAMES[self.metric],
            evaluation_scope='final_sample_structure_not_diffusion_time_force',
            status='skipped', exact_score=None, guidance_score=None,
            raw_status='skipped', guidance_status='skipped',
            **self._metadata[index])
        if self.active[index]:
          cached = self.reference_weights[index]
          region = (cached if self.source == 'reference' else current
                    if self.source == 'noisy'
                    else 1 - (1 - cached) * (1 - current))
          coverage = np.any(self._protein_coverage(self.atom_mask[index]), axis=-1)
          effective = region * coverage
          record.update(
              protein_coverage=self._coverage(self.atom_mask[index]),
              cached_weights=self._weight_summary(cached),
              effective_weights=self._weight_summary(effective))
          if self.source in ('noisy', 'combined'):
            record['current_weights'] = self._weight_summary(current)
            record['moving_weights_scope'] = 'completed_final_sample_evaluation'
          try:
            raw = _score_record(self._score(
                sample, self.positions[index], self.atom_mask[index]))
          except (ValueError, RuntimeError) as exc:
            raw = dict(status='skipped', reason=f'scoring failed: {exc}',
                       exact_score=None, smooth_score=None)
          record.update(raw=raw, raw_status=raw['status'],
                        raw_reason=raw['reason'], exact_score=raw['exact_score'])
          try:
            guidance = _score_record(self._guidance_score(
                sample, self.positions[index], self.atom_mask[index], effective))
            if int(current_reason) != 0:
              guidance.update(status='skipped',
                              reason=lm.reason_name(current_reason),
                              exact_score=None, smooth_score=None)
          except (ValueError, RuntimeError) as exc:
            guidance = dict(status='skipped', reason=f'scoring failed: {exc}',
                            exact_score=None, smooth_score=None)
          record.update(
              guidance=guidance, guidance_status=guidance['status'],
              guidance_reason=guidance['reason'], status=guidance['status'],
              guidance_score=guidance['smooth_score'])
        else:
          reason = self._fixed_reasons[index] or 'inactive'
          record.update(reason=reason, raw_reason=reason, guidance_reason=reason)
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
    samples = self._samples(result)
    confidence = np.asarray(history_plddt_mask, bool)
    if confidence.shape != self._fit_residues.shape:
      raise ValueError('History pLDDT mask has the wrong shape.')
    admission = np.asarray(result['diffusion_samples']['bias_mask'], bool)
    if admission.shape != (self.num_samples,):
      raise ValueError('History admission mask has the wrong shape.')
    self._next_seed += 1
    history_residues = confidence & self._fit_residues
    ca_usable = np.count_nonzero(history_residues) >= 3
    selected_proteins = self._protein_coverage_from_context()
    observed = self._target_mask & (
        ~selected_proteins | history_residues[:, None])
    seed = int(seed if seed is not None else index)
    query_ligand = self._layout[0].ravel()[self.context['ligand_indices'][0]]
    for sample_index, sample in enumerate(samples):
      slot = self.external_count + index * self.num_samples + sample_index
      self.names[slot] = f'history:seed-{seed}:sample-{sample_index}'
      self._metadata[slot] = dict(
          reference_origin='history', completed_seed=seed,
          query_ligand_chain=str(query_ligand),
          reference_ligand_chain=str(query_ligand),
          ligand_resolution='completed_query_structure')
      record = dict(
          event='history_admission', seed=seed, sample=sample_index,
          reference=self.names[slot], metric=self.metric, source=self.source,
          radius=self.radius, falloff=self.falloff,
          guidance_name=_GUIDANCE_NAMES[self.metric], **self._metadata[slot])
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
          clean = np.where(np.isfinite(sample), sample, 0)
          weights, evaluated = self._admission(
              clean, observed, weight_mask=self._target_mask)
        except (ValueError, RuntimeError) as exc:
          reason = str(exc)
      if reason is None:
        _, reason, admission_details = ha.decide(
            self, sample, seed_index=index,
            legacy_admitted=bool(admission[sample_index]))
      if reason is None:
        self.positions[slot] = clean
        self.atom_mask[slot] = observed
        self.residue_mask[slot] = history_residues
        self.reference_weights[slot] = weights
        self.active[slot] = True
        record.update(
            cached_weights=self._weight_summary(weights),
            protein_coverage=self._coverage(observed),
            admission_guidance=_score_record(evaluated))
      record.update(status='admitted' if reason is None else 'skipped',
                    reason=reason, **admission_details)
      self.diagnostics.append(record)
