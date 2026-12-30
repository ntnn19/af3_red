# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Host-side fixed external references and optional generated history.

This module deliberately has no JAX, model, or native-parser dependencies.
Only earlier seeds are stored; the last seed needs no extra reference slots.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class RepulsionBank:
  positions: np.ndarray
  active: np.ndarray
  residue_mask: np.ndarray
  history_anchor_mask: np.ndarray
  external_count: int
  num_samples: int
  num_seeds: int
  history_enabled: bool
  _layout: tuple[np.ndarray, ...]
  _fit_residues: np.ndarray
  _next_seed: int = 0

  @classmethod
  def create(
      cls, example, *, num_seeds, num_samples, fit_mask,
      external=None, history_enabled=True,
  ):
    if num_seeds < 1 or num_samples < 1:
      raise ValueError('num_seeds and num_samples must be positive.')
    layout = example['token_atoms_layout'].item()
    atom_mask = np.asarray(example['pred_dense_atom_mask'], dtype=bool)
    ca_mask = (
        (np.asarray(layout.atom_name) == 'CA')
        & atom_mask
        & np.asarray(fit_mask, dtype=bool)
        & np.asarray(example['is_protein'], dtype=bool)[:, None]
    )
    external_count = 0 if external is None else len(external.names)
    history_capacity = (
        num_samples * (num_seeds - 1) if history_enabled else 0
    )
    capacity = external_count + history_capacity
    positions = np.zeros((capacity, *atom_mask.shape, 3), dtype=np.float32)
    active = np.zeros(capacity, dtype=bool)
    residue_mask = np.zeros((capacity, atom_mask.shape[0]), dtype=bool)
    anchor_mask = np.zeros(capacity, dtype=bool)
    if external_count:
      if external.positions.shape != positions[:external_count].shape:
        raise ValueError('External-reference positions do not match the target.')
      if external.residue_mask.shape != residue_mask[:external_count].shape:
        raise ValueError('External-reference masks do not match the target.')
      coordinate_mask = getattr(external, 'coordinate_mask', None)
      if coordinate_mask is not None:
        if coordinate_mask.shape != residue_mask[:external_count].shape:
          raise ValueError('External-reference coordinate masks do not match the target.')
        all_ca = (
            (np.asarray(layout.atom_name) == 'CA') & atom_mask
            & np.asarray(example['is_protein'], bool)[:, None])
        for index, name in enumerate(external.names):
          covered = all_ca & coordinate_mask[index, :, None]
          if not np.isfinite(external.positions[index][covered]).all():
            raise ValueError(
                f'External reference {name!r} has nonfinite coordinate-covered CA.')
      for index, name in enumerate(external.names):
        selected = ca_mask & external.residue_mask[index, :, None]
        xyz = np.asarray(external.positions[index][selected], dtype=np.float64)
        if len(xyz) < 3 or not np.isfinite(xyz).all():
          raise ValueError(
              f'External reference {name!r} needs at least 3 finite mapped CA'
              ' positions after --fit_all/--fit_chain selection.'
          )
        if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
          raise ValueError(
              f'External reference {name!r} is collinear after fitting selection.'
          )
      positions[:external_count] = external.positions
      residue_mask[:external_count] = external.residue_mask
      active[:external_count] = True
    if history_capacity:
      anchor_mask[external_count:external_count + num_samples] = True
    return cls(
        positions=positions, active=active, residue_mask=residue_mask,
        history_anchor_mask=anchor_mask, external_count=external_count,
        num_samples=num_samples, num_seeds=num_seeds,
        history_enabled=history_enabled,
        _layout=cls._layout_arrays(example),
        _fit_residues=np.any(ca_mask, axis=-1),
    )

  @staticmethod
  def _layout_arrays(example):
    layout = example['token_atoms_layout'].item()
    return tuple(np.array(value, copy=True) for value in (
        layout.chain_id, layout.res_id, layout.atom_name,
        example['pred_dense_atom_mask'], example['is_protein'],
    ))

  def validate_layout(self, example):
    if any(
        not np.array_equal(before, after)
        for before, after in zip(
            self._layout, self._layout_arrays(example), strict=True
        )
    ):
      raise ValueError('Target atom layout changed between seeds.')

  def add_seed(self, result, history_plddt_mask):
    """Append one completed seed without overwriting fixed external references.

    The first generated seed defines history anchors, never the external set.
    Its references are admitted unconditionally when there is adequate overlap;
    later admissions follow the sampler's first-generated-seed restriction.
    """
    seed_index = self._next_seed
    if seed_index >= self.num_seeds:
      raise ValueError('More prediction seeds supplied than configured.')
    samples = np.asarray(
        result['diffusion_samples']['atom_positions'], dtype=np.float32
    )
    if samples.shape != (self.num_samples, *self.positions.shape[1:]):
      raise ValueError('Prediction sample shape does not match the reference bank.')
    if not np.isfinite(samples).all():
      raise ValueError('Prediction contains nonfinite coordinates.')
    if not self.history_enabled or seed_index == self.num_seeds - 1:
      self._next_seed += 1
      return
    confidence = np.asarray(history_plddt_mask, dtype=bool)
    if confidence.shape != (self.positions.shape[1],):
      raise ValueError('History pLDDT mask has the wrong shape.')
    admission = np.asarray(
        result['diffusion_samples']['bias_mask'], dtype=bool
    )
    if admission.shape != (self.num_samples,):
      raise ValueError('History admission mask has the wrong shape.')
    start = self.external_count + seed_index * self.num_samples
    stop = start + self.num_samples
    self.positions[start:stop] = samples
    # A ligand/calcium atom named CA is not a protein C-alpha. Keep it out
    # of history fits and forces even if its confidence exceeds the cutoff.
    self.residue_mask[start:stop] = confidence & self._fit_residues
    usable = np.count_nonzero(confidence & self._fit_residues) >= 3
    self.active[start:stop] = usable & (
        np.ones(self.num_samples, dtype=bool) if seed_index == 0 else admission
    )
    self._next_seed += 1
