# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Diffusion Head."""

from collections.abc import Callable

from alphafold3.common import base_config
from alphafold3.model import feat_batch
from alphafold3.model import model_config
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import diffusion_transformer
from alphafold3.model.network import featurization
from alphafold3.model.network import noise_level_embeddings
import chex
import haiku as hk
import jax
import jax.numpy as jnp

# AF3_ReD
from alphafold3.model import bias
from alphafold3.model import ligand_metrics
from alphafold3.model import pocket_bias
from alphafold3.model import dual_guidance
from alphafold3.model import adaptive_guidance

# Carefully measured by averaging multimer training set.
SIGMA_DATA = 16.0


def random_rotation(key):
  # Create a random rotation (Gram-Schmidt orthogonalization of two
  # random normal vectors)
  v0, v1 = jax.random.normal(key, shape=(2, 3))
  e0 = v0 / jnp.maximum(1e-10, jnp.linalg.norm(v0))
  v1 = v1 - e0 * jnp.dot(v1, e0, precision=jax.lax.Precision.HIGHEST)
  e1 = v1 / jnp.maximum(1e-10, jnp.linalg.norm(v1))
  e2 = jnp.cross(e0, e1)
  return jnp.stack([e0, e1, e2])


def random_augmentation(
    rng_key: jnp.ndarray,
    positions: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
  """Apply random rigid augmentation.

  Args:
    rng_key: random key
    positions: atom positions of shape (<common_axes>, 3)
    mask: per-atom mask of shape (<common_axes>,)

  Returns:
    Transformed positions with the same shape as input positions.
  """
  rotation_key, translation_key = jax.random.split(rng_key)

  center = utils.mask_mean(
      mask[..., None], positions, axis=(-2, -3), keepdims=True, eps=1e-6
  )
  rot = random_rotation(rotation_key)
  translation = jax.random.normal(translation_key, shape=(3,))

  augmented_positions = (
      jnp.einsum(
          '...i,ij->...j',
          positions - center,
          rot,
          precision=jax.lax.Precision.HIGHEST,
      )
      + translation
  )
  return augmented_positions * mask[..., None]


def noise_schedule(t, smin=0.0004, smax=160.0, p=7):
  return (
      SIGMA_DATA
      * (smax ** (1 / p) + t * (smin ** (1 / p) - smax ** (1 / p))) ** p
  )


class ConditioningConfig(base_config.BaseConfig):
  pair_channel: int
  seq_channel: int
  prob: float


class SampleConfig(base_config.BaseConfig):
  steps: int
  gamma_0: float = 0.8
  gamma_min: float = 1.0
  noise_scale: float = 1.003
  step_scale: float = 1.5
  num_samples: int = 1


class DiffusionHead(hk.Module):
  """Denoising Diffusion Head."""

  class Config(
      atom_cross_attention.AtomCrossAttEncoderConfig,
      atom_cross_attention.AtomCrossAttDecoderConfig,
  ):
    """Configuration for DiffusionHead."""

    eval_batch_size: int = 5
    eval_batch_dim_shard_size: int = 5
    conditioning: ConditioningConfig = base_config.autocreate(
        prob=0.8, pair_channel=128, seq_channel=384
    )
    eval: SampleConfig = base_config.autocreate(
        num_samples=5,
        steps=200,
    )
    transformer: diffusion_transformer.Transformer.Config = (
        base_config.autocreate()
    )

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name='diffusion_head',
  ):
    self.config = config
    self.global_config = global_config
    super().__init__(name=name)

  @hk.transparent
  def _conditioning(
      self,
      batch: feat_batch.Batch,
      embeddings: dict[str, jnp.ndarray],
      noise_level: jnp.ndarray,
      use_conditioning: bool,
  ) -> tuple[jnp.ndarray, jnp.ndarray]:
    single_embedding = use_conditioning * embeddings['single']
    pair_embedding = use_conditioning * embeddings['pair']

    rel_features = featurization.create_relative_encoding(
        batch.token_features, max_relative_idx=32, max_relative_chain=2
    ).astype(pair_embedding.dtype)
    features_2d = jnp.concatenate([pair_embedding, rel_features], axis=-1)
    pair_cond = hm.Linear(
        self.config.conditioning.pair_channel,
        precision='highest',
        name='pair_cond_initial_projection',
    )(
        hm.LayerNorm(
            use_fast_variance=False,
            create_offset=False,
            name='pair_cond_initial_norm',
        )(features_2d)
    )

    for idx in range(2):
      pair_cond += diffusion_transformer.transition_block(
          pair_cond, 2, self.global_config, name=f'pair_transition_{idx}'
      )

    target_feat = embeddings['target_feat']
    features_1d = jnp.concatenate([single_embedding, target_feat], axis=-1)
    single_cond = hm.LayerNorm(
        use_fast_variance=False,
        create_offset=False,
        name='single_cond_initial_norm',
    )(features_1d)
    single_cond = hm.Linear(
        self.config.conditioning.seq_channel,
        precision='highest',
        name='single_cond_initial_projection',
    )(single_cond)

    noise_embedding = noise_level_embeddings.noise_embeddings(
        sigma_scaled_noise_level=noise_level / SIGMA_DATA
    )
    single_cond += hm.Linear(
        self.config.conditioning.seq_channel,
        precision='highest',
        name='noise_embedding_initial_projection',
    )(
        hm.LayerNorm(
            use_fast_variance=False,
            create_offset=False,
            name='noise_embedding_initial_norm',
        )(noise_embedding)
    )

    for idx in range(2):
      single_cond += diffusion_transformer.transition_block(
          single_cond, 2, self.global_config, name=f'single_transition_{idx}'
      )

    return single_cond, pair_cond

  def __call__(
      self,
      # positions_noisy.shape: (num_token, max_atoms_per_token, 3)
      positions_noisy: jnp.ndarray,
      noise_level: jnp.ndarray,
      batch: feat_batch.Batch,
      embeddings: dict[str, jnp.ndarray],
      use_conditioning: bool,
  ) -> jnp.ndarray:

    with utils.bfloat16_context():
      # Get conditioning
      trunk_single_cond, trunk_pair_cond = self._conditioning(
          batch=batch,
          embeddings=embeddings,
          noise_level=noise_level,
          use_conditioning=use_conditioning,
      )

      # Extract features
      sequence_mask = batch.token_features.mask
      atom_mask = batch.predicted_structure_info.atom_mask

      # Position features
      act = positions_noisy * atom_mask[..., None]
      act = act / jnp.sqrt(noise_level**2 + SIGMA_DATA**2)

      enc = atom_cross_attention.atom_cross_att_encoder(
          token_atoms_act=act,
          trunk_single_cond=embeddings['single'],
          trunk_pair_cond=trunk_pair_cond,
          config=self.config,
          global_config=self.global_config,
          batch=batch,
          name='diffusion',
      )
      act = enc.token_act

      # Token-token attention
      chex.assert_shape(act, (None, self.config.per_token_channels))
      act = jnp.asarray(act, dtype=jnp.float32)

      act += hm.Linear(
          act.shape[-1],
          precision='highest',
          initializer=self.global_config.final_init,
          name='single_cond_embedding_projection',
      )(
          hm.LayerNorm(
              use_fast_variance=False,
              create_offset=False,
              name='single_cond_embedding_norm',
          )(trunk_single_cond)
      )

      act = jnp.asarray(act, dtype=jnp.float32)
      trunk_single_cond = jnp.asarray(trunk_single_cond, dtype=jnp.float32)
      trunk_pair_cond = jnp.asarray(trunk_pair_cond, dtype=jnp.float32)
      sequence_mask = jnp.asarray(sequence_mask, dtype=jnp.float32)

      transformer = diffusion_transformer.Transformer(
          self.config.transformer, self.global_config
      )
      act = transformer(
          act=act,
          single_cond=trunk_single_cond,
          mask=sequence_mask,
          pair_cond=trunk_pair_cond,
      )
      act = hm.LayerNorm(
          use_fast_variance=False, create_offset=False, name='output_norm'
      )(act)
      # (n_tokens, per_token_channels)

      # (Possibly) atom-granularity decoder
      assert isinstance(enc, atom_cross_attention.AtomCrossAttEncoderOutput)
      position_update = atom_cross_attention.atom_cross_att_decoder(
          token_act=act,
          enc=enc,
          config=self.config,
          global_config=self.global_config,
          batch=batch,
          name='diffusion',
      )

      skip_scaling = SIGMA_DATA**2 / (noise_level**2 + SIGMA_DATA**2)
      out_scaling = (
          noise_level * SIGMA_DATA / jnp.sqrt(noise_level**2 + SIGMA_DATA**2)
      )
    # End `with utils.bfloat16_context()`.

    return (
        skip_scaling * positions_noisy + out_scaling * position_update
    ) * atom_mask[..., None]

# AF3_ReD
#def sample(
#    denoising_step: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
#    batch: feat_batch.Batch,
#    key: jnp.ndarray,
#    config: SampleConfig,
#) -> dict[str, jnp.ndarray]:
def sample(
    denoising_step: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    batch: feat_batch.Batch,
    key: jnp.ndarray,
    config: SampleConfig,
    bias_positions: jnp.ndarray,
    bias_mask: jnp.ndarray,
    fit_mask: jnp.ndarray,
    n_smooth : int,
    bias_sigma : float,
    bias_weight : float,
    bias_tmin : float,
    bias_restrict : bool,
    cut_rmsd: float,
    bias_residue_mask: jnp.ndarray | None = None,
    history_anchor_mask: jnp.ndarray | None = None,
    reference_atom_mask: jnp.ndarray | None = None,
    ligand_metric_context: dict[str, jnp.ndarray] | None = None,
    repulsion_metric: str = 'ca_rmsd',
    repulsion_lddt_softness: float = 0.1,
    pocket_bias_enabled: bool = False,
    pocket_source: str = 'reference',
    pocket_radius: float = 6.0,
    pocket_falloff: float = 4.0,
    pocket_reference_weights: jnp.ndarray | None = None,
    bias_mode: str = 'repel',
    dual_reference_sets: tuple | None = None,
    adaptive_reference_bank: dict | None = None,
) -> dict[str, jnp.ndarray]:
  """Sample using denoiser on batch.

  Args:
    denoising_step: the denoising function.
    batch: the batch
    key: random key
    config: config for the sampling process (e.g. number of denoising steps,
      etc.)

  Returns:
    a dict
      {
         'atom_positions': jnp.array(...)       # shape (<common_axes>, 3)
         'mask': jnp.array(...)                 # shape (<common_axes>,)
      }
    where the <common_axes> are
    (num_samples, num_tokens, max_atoms_per_token)
  """

  if repulsion_metric not in ('ca_rmsd', 'bisymrmsd', 'lddt_pli'):
    raise ValueError(f'Unknown repulsion metric: {repulsion_metric!r}.')
  if bias_mode not in ('repel', 'attract'):
    raise ValueError(f'Unknown bias mode: {bias_mode!r}.')
  dual_enabled = dual_reference_sets is not None
  adaptive_enabled = adaptive_reference_bank is not None
  if adaptive_enabled and (dual_enabled or repulsion_metric != 'bisymrmsd'
                           or bias_mode != 'repel'):
    raise ValueError('Adaptive guidance requires BiSyRMSD, no dual sets, and'
                     ' no fixed attraction mode.')
  if not dual_enabled and not adaptive_enabled and (repulsion_metric != 'ca_rmsd' or pocket_bias_enabled) and (
      reference_atom_mask is None or ligand_metric_context is None
  ):
    raise ValueError('Ligand repulsion requires atom masks and metric context.')
  if not dual_enabled and not adaptive_enabled and pocket_bias_enabled and pocket_reference_weights is None:
    raise ValueError('Pocket guidance requires cached reference weights.')
  track_reasons = not dual_enabled and not adaptive_enabled and (
      repulsion_metric != 'ca_rmsd' or pocket_bias_enabled)
  mask = batch.predicted_structure_info.atom_mask
  # AF3_ReD
  atom_name_chars = batch.ref_structure.atom_name_chars
  ca_char = jnp.array([35, 33, 0, 0])
  ca_mask = jnp.all(atom_name_chars == ca_char, axis=-1) * fit_mask
  chain_id = jnp.array(batch.token_features.asym_id) * fit_mask[:, 0]

  def apply_denoising_step(carry, noise_level):
    # AF3_ReD
    #key, positions, noise_level_prev = carry
    if not track_reasons:
      key, positions, noise_level_prev, next_bias_mask = carry
    else:
      key, positions, noise_level_prev, next_bias_mask, reason_counts = carry
    key, key_noise, key_aug = jax.random.split(key, 3)

    positions = random_augmentation(
        rng_key=key_aug, positions=positions, mask=mask
    )

    gamma = config.gamma_0 * (noise_level > config.gamma_min)
    t_hat = noise_level_prev * (1 + gamma)

    noise_scale = config.noise_scale * jnp.sqrt(t_hat**2 - noise_level_prev**2)
    noise = noise_scale * jax.random.normal(key_noise, positions.shape)
    positions_noisy = positions + noise

    positions_denoised = denoising_step(positions_noisy, t_hat)
    grad = (positions_noisy - positions_denoised) / t_hat

    # AF3_ReD
    if adaptive_enabled:
      attract_grad, repel_grad, adaptive_info = adaptive_guidance.gradients(
          positions_noisy, adaptive_reference_bank,
          noise_level=noise_level, bias_tmin=bias_tmin,
          sigma=bias_sigma, weight=bias_weight,
          pocket_enabled=pocket_bias_enabled, source=pocket_source,
          radius=pocket_radius, falloff=pocket_falloff,
          softness=repulsion_lddt_softness)
      base_grad = grad
      net_grad = attract_grad + repel_grad
    elif dual_enabled:
      attract_grad, repel_grad, dual_reasons = dual_guidance.gradients(
          positions_noisy, dual_reference_sets, metric=repulsion_metric,
          noise_level=noise_level, bias_tmin=bias_tmin, mask=mask,
          ca_mask=ca_mask, chain_id=chain_id, n_smooth=n_smooth,
          pocket_enabled=pocket_bias_enabled, source=pocket_source,
          radius=pocket_radius, falloff=pocket_falloff,
          softness=repulsion_lddt_softness)
      base_grad = grad
      net_grad = attract_grad + repel_grad
    elif pocket_bias_enabled:
      pocket_grad, _, reasons = pocket_bias.energy_and_grad(
          positions_noisy, bias_positions, reference_atom_mask, bias_mask,
          ligand_metric_context, repulsion_metric, noise_level,
          bias_sigma, bias_weight, bias_tmin, repulsion_lddt_softness,
          reference_weights=pocket_reference_weights, source=pocket_source,
          radius=pocket_radius, falloff=pocket_falloff, mode=bias_mode,
      )
      grad += pocket_grad
      reason_counts += jax.nn.one_hot(
          reasons, len(ligand_metrics.REASON_NAMES), dtype=jnp.int32
      )
    elif repulsion_metric == 'ca_rmsd':
      grad += bias.bias_grad(
          positions_noisy,
          bias_positions,
          mask,
          ca_mask,
          bias_mask,
          chain_id,
          noise_level,
          n_smooth,
          bias_sigma,
          bias_weight,
          bias_tmin,
          reference_residue_mask=bias_residue_mask,
          mode=bias_mode,
      )
    else:
      ligand_grad, _, reasons = ligand_metrics.energy_and_grad(
          positions_noisy, bias_positions, reference_atom_mask, bias_mask,
          ligand_metric_context, repulsion_metric, noise_level,
          bias_sigma, bias_weight, bias_tmin, repulsion_lddt_softness,
          mode=bias_mode,
      )
      grad += ligand_grad
      reason_counts += jax.nn.one_hot(
          reasons, len(ligand_metrics.REASON_NAMES), dtype=jnp.int32
      )

    d_t = noise_level - t_hat
    if dual_enabled or adaptive_enabled:
      scale = config.step_scale * d_t
      positions_out, realized_delta = dual_guidance.integrate_step(
          positions_noisy, base_grad, net_grad, scale)
      dual_stats, cancellation = dual_guidance.step_diagnostics(
          scale * attract_grad, scale * repel_grad, scale * net_grad,
          realized_delta, mask)
    else:
      positions_out = positions_noisy + config.step_scale * d_t * grad

    # AF3_ReD
    rmsd = bias.get_rmsd(
        positions_out,
        bias_positions,
        ca_mask,
        bias_mask,
        reference_residue_mask=bias_residue_mask,
    )
    if bias_restrict:
        if history_anchor_mask is None:
            next_bias_mask = jnp.any(rmsd[:config.num_samples] < cut_rmsd)
        else:
            # External references never redefine the first generated seed.
            # This selects future history entries, not fixed external activity.
            next_bias_mask = jnp.any(
                history_anchor_mask & (rmsd < cut_rmsd)
            )
    else:
        next_bias_mask = True

    # AF3_ReD
    #return (key, positions_out, noise_level), positions_out
    next_carry = (key, positions_out, noise_level, next_bias_mask)
    if track_reasons:
      next_carry += (reason_counts,)
    if adaptive_enabled:
      return next_carry, (dual_stats, adaptive_info)
    if dual_enabled:
      return next_carry, (dual_stats, cancellation, dual_reasons)
    return next_carry, positions_out

  num_samples = config.num_samples

  noise_levels = noise_schedule(jnp.linspace(0, 1, config.steps + 1))

  key, noise_key = jax.random.split(key)
  positions = jax.random.normal(noise_key, (num_samples,) + mask.shape + (3,))
  positions *= noise_levels[0]

  init = (
      jax.random.split(key, num_samples),
      positions,
      jnp.tile(noise_levels[None, 0], (num_samples,)),
      jnp.zeros((num_samples,), dtype=jnp.bool_),
  )
  if track_reasons:
    init += (jnp.zeros(
        (num_samples, bias_positions.shape[0], len(ligand_metrics.REASON_NAMES)),
        dtype=jnp.int32,
    ),)

  apply_denoising_step = hk.vmap(
      apply_denoising_step, in_axes=(0, None), split_rng=(not hk.running_init())
  )
  result, scan_output = hk.scan(
      apply_denoising_step, init, noise_levels[1:], unroll=4)
  # AF3_ReD
  #_, positions_out, _ = result
  if not track_reasons:
    _, positions_out, _, next_bias_mask = result
  else:
    _, positions_out, _, next_bias_mask, reason_counts = result

  final_dense_atom_mask = jnp.tile(mask[None], (num_samples, 1, 1))

  # AF3_ReD
  #return {'atom_positions': positions_out, 'mask': final_dense_atom_mask}
  output = {'atom_positions': positions_out, 'mask': final_dense_atom_mask, 'bias_mask': next_bias_mask}
  if track_reasons:
    output['repulsion_reason_counts'] = reason_counts
  if adaptive_enabled:
    stats_trace, info_trace = scan_output
    output['adaptive_bias_diagnostics'] = dual_guidance.summarize(stats_trace)
    output['adaptive_history_diagnostics'] = jax.tree.map(
        lambda counts: jnp.sum(counts, axis=0), info_trace)
  if dual_enabled:
    stats_trace, cancellation_trace, reasons_trace = scan_output
    output['dual_bias_diagnostics'] = dual_guidance.summarize(stats_trace)
    output['dual_bias_mean_cancellation_fraction'] = jnp.mean(
        cancellation_trace, axis=0)
    output['repulsion_reason_counts_by_role'] = {
        role: jnp.sum(counts, axis=0)
        for role, counts in reasons_trace.items()}
  return output
