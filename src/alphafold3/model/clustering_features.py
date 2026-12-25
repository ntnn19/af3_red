"""Parameter-free, sample-specific pooling of confidence-head activations.

The host-side context uses the *target* dense atom layout, not reference atoms
or CCD chemistry.  Only observed selected ligand heavy atoms and protein CAs
participate in pocket distances (a [ligand_atoms, protein_CAs] calculation).
The returned feature is three separately unit-normalized blocks: ligand single,
ligand->protein pair, and protein->ligand pair.  Its squared norm is three;
ordinary cosine therefore gives each block equal weight.

This is a descriptive representation, not a pose-quality score.  Invalid
samples return a finite all-zero sentinel and must not enter clustering.
"""

import hashlib

import jax.numpy as jnp
import numpy as np


OK = 0
NONFINITE_COORDINATES = 1
NONFINITE_ACTIVATIONS = 2
INVALID_POCKET_WEIGHTS = 3
NONFINITE_FEATURES = 4
ZERO_NORM = 5
INVALID_CONTEXT = 6
EMPTY_SELECTION = 7

_REASONS = {
    OK: 'ok',
    NONFINITE_COORDINATES: 'nonfinite_coordinates',
    NONFINITE_ACTIVATIONS: 'nonfinite_activations',
    INVALID_POCKET_WEIGHTS: 'invalid_pocket_weights',
    NONFINITE_FEATURES: 'nonfinite_features',
    ZERO_NORM: 'zero_norm',
    INVALID_CONTEXT: 'invalid_context',
    EMPTY_SELECTION: 'empty_selection',
}


def reason_name(code) -> str:
  """Return the stable host-side name of a scalar device reason code."""
  return _REASONS.get(int(code), 'unknown')


def _binary_mask(value, name):
  mask = np.asarray(value)
  if mask.dtype.kind not in 'biuf' or not np.all(np.isfinite(mask)):
    raise ValueError(f'{name} must contain finite binary values.')
  if not np.all((mask == 0) | (mask == 1)):
    raise ValueError(f'{name} must contain finite binary values.')
  return mask.astype(bool)


def _layout_arrays(example):
  layout = example['token_atoms_layout']
  if isinstance(layout, np.ndarray):
    layout = layout.item()
  mask = _binary_mask(example['pred_dense_atom_mask'], 'pred_dense_atom_mask')
  if mask.ndim != 2 or not all(mask.shape):
    raise ValueError('Target dense atom mask must have nonempty shape [T,A].')
  arrays = tuple(np.asarray(getattr(layout, field)) for field in (
      'chain_id', 'res_id', 'atom_name', 'atom_element'))
  if any(a.shape != mask.shape for a in arrays):
    raise ValueError('Target atom layout must have matching [T,A] arrays.')
  protein = _binary_mask(example['is_protein'], 'is_protein')
  if protein.shape != mask.shape[:1]:
    raise ValueError('is_protein must have shape [T].')
  chains, _, names, elements = arrays
  for name, arr in (
      ('chain_id', chains), ('atom_name', names), ('atom_element', elements)):
    if np.any(mask & np.isin(arr.astype(str), ['', '?', '.', 'None'])):
      raise ValueError(f'Observed target atoms require {name} identities.')
  return arrays, mask, protein


def layout_signature(example) -> str:
  """Return a deterministic layout signature for checking context reuse.

  Includes padding and the target/protein masks, but no coordinates or random
  reference conformers.  Context must be rebuilt if this signature changes.
  """
  arrays, mask, protein = _layout_arrays(example)
  digest = hashlib.sha256()
  for arr in (*arrays, mask, protein):
    digest.update(str(arr.shape).encode())
    # Length-prefix strings: unambiguous even for object/string input arrays.
    for value in arr.ravel():
      raw = str(value).encode('utf-8')
      digest.update(len(raw).to_bytes(8, 'little'))
      digest.update(raw)
  return digest.hexdigest()


def make_context(
    example, fold_input, *, ligand_chain=None, radius=6., falloff=4.
) -> dict:
  """Build a JAX-compatible array-only context for one selected query ligand.

  All declared query ligand chains count towards ambiguity; callers must select
  explicitly when there is more than one.  Protein tokens lacking an observed
  CA have no pocket position and are excluded.  Ligand tokens are unique token
  indices containing observed selected heavy atoms, so atomized and multi-atom
  tokens are both supported without overcounting their single activations.
  Missing ligand heavy atoms or missing protein CAs are host-side errors.
  """
  for name, value in (('radius', radius), ('falloff', falloff)):
    value_array = np.asarray(value)
    if (value_array.ndim != 0 or value_array.dtype.kind not in 'iuf'
        or not np.isfinite(value_array) or value_array <= 0):
      raise ValueError(f'{name} must be finite and strictly positive.')
    with np.errstate(over='ignore', under='ignore'):
      as_float32 = np.float32(value_array)
    if not np.isfinite(as_float32) or as_float32 <= 0:
      raise ValueError(f'{name} must be representable as positive float32.')
  (chains, _, names, elements), mask, protein = _layout_arrays(example)
  ligand_chains = list(getattr(fold_input, 'ligand_chains', ()) or
                       getattr(fold_input, 'ligands', ()) or ())
  if not ligand_chains:
    ligand_chains = [c for c in fold_input.chains
                     if hasattr(c, 'smiles') or hasattr(c, 'ccd_ids')]
  ligand_ids = [c.id for c in ligand_chains]
  if ligand_chain is None:
    if len(ligand_ids) != 1:
      raise ValueError(
          'Select one query ligand chain explicitly when absent or ambiguous; '
          f'available chains: {ligand_ids}.')
    ligand_chain = ligand_ids[0]
  if ligand_chain not in ligand_ids:
    raise ValueError(f'Query ligand chain {ligand_chain!r} not found.')
  heavy = mask & ~np.isin(
      np.char.upper(elements.astype(str)), ['H', 'D', 'T'])
  ligand_mask = heavy & (chains == ligand_chain)
  if np.any(ligand_mask & protein[:, None]):
    raise ValueError('Selected ligand chain overlaps protein tokens.')
  ligand_atoms = np.flatnonzero(ligand_mask)
  if not ligand_atoms.size:
    raise ValueError('Selected ligand must have observed target heavy atoms.')
  ligand_tokens = np.flatnonzero(ligand_mask.any(axis=1))
  if np.any(mask[ligand_tokens] & (chains[ligand_tokens] != ligand_chain)):
    raise ValueError('Selected ligand tokens mix atoms from multiple chains.')
  ca_mask = mask & protein[:, None] & (names == 'CA')
  if np.any(ca_mask & (np.char.upper(elements.astype(str)) != 'C')):
    raise ValueError('Protein CA atoms must have carbon element identities.')
  if np.any(ca_mask.sum(axis=1) > 1):
    raise ValueError('Protein tokens may contain at most one observed CA.')
  protein_tokens = np.flatnonzero(ca_mask.any(axis=1))
  if not protein_tokens.size:
    raise ValueError('Protein must have observed target CA atoms.')
  return {
      'ligand_token_indices': ligand_tokens.astype(np.int32),
      'ligand_atom_indices': ligand_atoms.astype(np.int32),
      'protein_token_indices': protein_tokens.astype(np.int32),
      'protein_ca_indices': np.flatnonzero(ca_mask).astype(np.int32),
      'model_atom_mask': mask.copy(),
      'radius': np.asarray(radius, np.float32),
      'falloff': np.asarray(falloff, np.float32),
  }


def pool_features(
    single_act, pair_act, dense_atom_positions, context
) -> dict:
  """Pool one sample after the confidence PairFormer, without parameters.

  Shapes are single [T,Cs], pair [T,T,Cp], coordinates [T,A,3].
  Use jax.vmap (or the model's sharded_map) over samples; context is unbatched.
  Nonfinite *selected* values invalidate even if their pocket weight is zero.
  Unselected, hydrogen and padded atom coordinates/activations are ignored.
  Context is normally created and validated once on the host by make_context.
  """
  single = jnp.asarray(single_act, jnp.float32)
  pair = jnp.asarray(pair_act, jnp.float32)
  positions = jnp.asarray(dense_atom_positions, jnp.float32)
  target_shape = context['model_atom_mask'].shape
  if (len(target_shape) != 2 or positions.shape != (*target_shape, 3)
      or single.ndim != 2 or single.shape[0] != target_shape[0]
      or pair.ndim != 3 or pair.shape[:2] != (target_shape[0],) * 2):
    raise ValueError('Activations/coordinates must match context dense layout.')
  ligand_tokens = jnp.asarray(context['ligand_token_indices'], jnp.int32)
  ligand_atoms = jnp.asarray(context['ligand_atom_indices'], jnp.int32)
  protein_tokens = jnp.asarray(context['protein_token_indices'], jnp.int32)
  protein_cas = jnp.asarray(context['protein_ca_indices'], jnp.int32)

  def result(vector, reason):
    valid = reason == OK
    return {
        'pose_cluster_features': jnp.where(valid, vector, jnp.zeros_like(vector)),
        'pose_cluster_valid': jnp.asarray(valid, jnp.bool_),
        'pose_cluster_reason': jnp.asarray(reason, jnp.int32),
    }

  if not all((ligand_tokens.size, ligand_atoms.size,
              protein_tokens.size, protein_cas.size)):
    return result(jnp.zeros(single.shape[-1] + 2 * pair.shape[-1],
                            jnp.float32), EMPTY_SELECTION)
  if protein_tokens.shape != protein_cas.shape:
    raise ValueError('Each selected protein token requires one CA index.')

  ligand_xyz = positions.reshape(-1, 3)[ligand_atoms]
  protein_xyz = positions.reshape(-1, 3)[protein_cas]
  finite_coords = (jnp.all(jnp.isfinite(ligand_xyz))
                   & jnp.all(jnp.isfinite(protein_xyz)))
  ls = single[ligand_tokens]
  lp = pair[ligand_tokens[:, None], protein_tokens[None, :]]
  pl = pair[protein_tokens[None, :], ligand_tokens[:, None]]
  finite_acts = (jnp.all(jnp.isfinite(ls)) & jnp.all(jnp.isfinite(lp))
                 & jnp.all(jnp.isfinite(pl)))
  # Sanitize only after recording invalidity, so every output is finite.
  ligand_xyz = jnp.where(jnp.isfinite(ligand_xyz), ligand_xyz, 0.)
  protein_xyz = jnp.where(jnp.isfinite(protein_xyz), protein_xyz, 0.)
  distance = jnp.sqrt(jnp.min(jnp.sum(jnp.square(
      ligand_xyz[:, None, :] - protein_xyz[None, :, :]), axis=-1), axis=0))
  radius = jnp.asarray(context['radius'], jnp.float32)
  falloff = jnp.asarray(context['falloff'], jnp.float32)
  context_ok = (jnp.isfinite(radius) & (radius > 0)
                & jnp.isfinite(falloff) & (falloff > 0))
  safe_falloff = jnp.where(context_ok, falloff, 1.)
  weights = jnp.exp(-.5 * jnp.square(
      jnp.maximum(distance - radius, 0.) / safe_falloff))
  weight_sum = jnp.sum(weights)
  tiny = jnp.finfo(jnp.float32).tiny
  weights_ok = jnp.all(jnp.isfinite(weights)) & (weight_sum > tiny)
  denominator = jnp.maximum(weight_sum, tiny)
  ls, lp, pl = (jnp.where(jnp.isfinite(a), a, 0.) for a in (ls, lp, pl))
  blocks = (
      jnp.mean(ls, axis=0),
      jnp.sum(jnp.mean(lp, axis=0) * weights[:, None], axis=0) / denominator,
      jnp.sum(jnp.mean(pl, axis=0) * weights[:, None], axis=0) / denominator,
  )
  norms = tuple(jnp.linalg.norm(b) for b in blocks)
  pooled_finite = jnp.all(jnp.stack([
      jnp.all(jnp.isfinite(b)) & jnp.isfinite(n)
      for b, n in zip(blocks, norms, strict=True)]))
  nonzero = jnp.all(jnp.stack([n > tiny for n in norms]))
  vector = jnp.concatenate([
      b / jnp.maximum(n, tiny)
      for b, n in zip(blocks, norms, strict=True)])
  # Earlier conditions take precedence, giving deterministic reason accounting.
  reason = jnp.asarray(OK, jnp.int32)
  for condition, code in (
      (nonzero, ZERO_NORM),
      (pooled_finite, NONFINITE_FEATURES),
      (weights_ok, INVALID_POCKET_WEIGHTS),
      (finite_acts, NONFINITE_ACTIVATIONS),
      (finite_coords, NONFINITE_COORDINATES),
      (context_ok, INVALID_CONTEXT),
  ):
    reason = jnp.where(condition, reason, code)
  return result(vector, reason)
