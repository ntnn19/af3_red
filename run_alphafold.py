# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""AlphaFold 3 structure prediction script.

AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

To request access to the AlphaFold 3 model parameters, follow the process set
out at https://github.com/google-deepmind/alphafold3. You may only use these
if received directly from Google. Use is subject to terms of use available at
https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
"""

from collections.abc import Callable, Sequence
import copy
import csv
import dataclasses
import datetime
import functools
import json
import multiprocessing
import os
import pathlib
import shutil
import string
import textwrap
import time
import typing
from typing import overload

from absl import app
from absl import flags
from alphafold3.common import folding_input
from alphafold3.common import gpu_compatibility
from alphafold3.common import resources
from alphafold3.constants import chemical_components
import alphafold3.cpp
from alphafold3.data import featurisation
from alphafold3.data import pipeline
from alphafold3.jax.attention import attention
from alphafold3.model import features
from alphafold3.model import model
from alphafold3.model import params
from alphafold3.model import post_processing
from alphafold3.model.components import utils
import haiku as hk
import jax
from jax import numpy as jnp
import numpy as np

# AF3_ReD
from alphafold3.model import bias
from alphafold3.model import external_references
from alphafold3.model import ligand_references
from alphafold3.model import repulsion_bank
from alphafold3.model import pocket_references
from alphafold3.model import dual_options
from alphafold3.model import dual_references
from alphafold3.model import history_admission
from alphafold3.model import clustering_features
from alphafold3.model import exploration_options
from alphafold3.model import pose_clustering
from alphafold3.model import geometry_quality
from alphafold3.model import geometry_quality_outputs

_HOME_DIR = pathlib.Path(os.environ.get('HOME'))
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'

_CLUSTER_MODELS = flags.DEFINE_bool(
    'cluster_models', False, 'Cluster sample-specific confidence-head pose features in memory.')
_CLUSTER_K = flags.DEFINE_integer(
    'cluster_k', None, 'Explicit number of ligand-pose clusters; required with --cluster_models.')
_CLUSTER_LIGAND_CHAIN = flags.DEFINE_string(
    'cluster_ligand_chain', None, 'Query ligand chain to cluster; required if ambiguous.')
_CLUSTER_POCKET_RADIUS = flags.DEFINE_float(
    'cluster_pocket_radius', 6., 'Clustering-only pocket radius (Å); independent of bias forces.')
_CLUSTER_POCKET_FALLOFF = flags.DEFINE_float(
    'cluster_pocket_falloff', 4., 'Clustering-only Gaussian pocket falloff (Å).')
_CLUSTER_MEMORY_MB = flags.DEFINE_integer(
    'cluster_memory_mb', 256, 'Maximum estimated clustering array workspace (MiB).')
_SWEEP_BIAS_WEIGHTS = flags.DEFINE_list(
    'sweep_bias_weights', None, 'Explicit comma-separated single-bank bias weights; opt-in sweep.')
_SWEEP_BIAS_SIGMAS = flags.DEFINE_list(
    'sweep_bias_sigmas', None, 'Explicit comma-separated single-bank Gaussian sigmas (Å).')
_GEOMETRY_QUALITY_LABELS = flags.DEFINE_bool(
    'geometry_quality_labels', False, 'Annotate final models with host-only geometry checks.')
_GEOMETRY_QUALITY_LIGAND_CHAIN = flags.DEFINE_string(
    'geometry_quality_ligand_chain', None, 'Query ligand chain for geometry annotations.')
_GEOMETRY_QUALITY_BOND_TOLERANCE = flags.DEFINE_float(
    'geometry_quality_bond_tolerance', .15, 'Relative bond-length annotation tolerance.')
_GEOMETRY_QUALITY_ANGLE_TOLERANCE = flags.DEFINE_float(
    'geometry_quality_angle_tolerance', 20., 'Bonded-angle annotation tolerance (degrees).')
_GEOMETRY_QUALITY_CLASH_SCALE = flags.DEFINE_float(
    'geometry_quality_clash_scale', .75, 'Van der Waals overlap annotation scale.')
_GEOMETRY_QUALITY_BLOCK_SIZE = flags.DEFINE_integer(
    'geometry_quality_block_size', 256, 'Host geometry distance block size.')


# Input and output paths.
_JSON_PATH = flags.DEFINE_string(
    'json_path',
    None,
    'Path to the input JSON file.',
)
_INPUT_DIR = flags.DEFINE_string(
    'input_dir',
    None,
    'Path to the directory containing input JSON files.',
)
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir',
    None,
    'Path to a directory where the results will be saved.',
)
MODEL_DIR = flags.DEFINE_string(
    'model_dir',
    _DEFAULT_MODEL_DIR.as_posix(),
    'Path to the model to use for inference.',
)

# Control which stages to run.
_RUN_DATA_PIPELINE = flags.DEFINE_bool(
    'run_data_pipeline',
    True,
    'Whether to run the data pipeline on the fold inputs.',
)
_RUN_INFERENCE = flags.DEFINE_bool(
    'run_inference',
    True,
    'Whether to run inference on the fold inputs.',
)

# Binary paths.
_JACKHMMER_BINARY_PATH = flags.DEFINE_string(
    'jackhmmer_binary_path',
    shutil.which('jackhmmer'),
    'Path to the Jackhmmer binary.',
)
_NHMMER_BINARY_PATH = flags.DEFINE_string(
    'nhmmer_binary_path',
    shutil.which('nhmmer'),
    'Path to the Nhmmer binary.',
)
_HMMALIGN_BINARY_PATH = flags.DEFINE_string(
    'hmmalign_binary_path',
    shutil.which('hmmalign'),
    'Path to the Hmmalign binary.',
)
_HMMSEARCH_BINARY_PATH = flags.DEFINE_string(
    'hmmsearch_binary_path',
    shutil.which('hmmsearch'),
    'Path to the Hmmsearch binary.',
)
_HMMBUILD_BINARY_PATH = flags.DEFINE_string(
    'hmmbuild_binary_path',
    shutil.which('hmmbuild'),
    'Path to the Hmmbuild binary.',
)

# Database paths.
DB_DIR = flags.DEFINE_multi_string(
    'db_dir',
    (_DEFAULT_DB_DIR.as_posix(),),
    'Path to the directory containing the databases. Can be specified multiple'
    ' times to search multiple directories in order.',
)

_SMALL_BFD_DATABASE_PATH = flags.DEFINE_string(
    'small_bfd_database_path',
    '${DB_DIR}/bfd-first_non_consensus_sequences.fasta',
    'Small BFD database path, used for protein MSA search.',
)
_MGNIFY_DATABASE_PATH = flags.DEFINE_string(
    'mgnify_database_path',
    '${DB_DIR}/mgy_clusters_2022_05.fa',
    'Mgnify database path, used for protein MSA search.',
)
_UNIPROT_CLUSTER_ANNOT_DATABASE_PATH = flags.DEFINE_string(
    'uniprot_cluster_annot_database_path',
    '${DB_DIR}/uniprot_all_2021_04.fa',
    'UniProt database path, used for protein paired MSA search.',
)
_UNIREF90_DATABASE_PATH = flags.DEFINE_string(
    'uniref90_database_path',
    '${DB_DIR}/uniref90_2022_05.fa',
    'UniRef90 database path, used for MSA search. The MSA obtained by '
    'searching it is used to construct the profile for template search.',
)
_NTRNA_DATABASE_PATH = flags.DEFINE_string(
    'ntrna_database_path',
    '${DB_DIR}/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
    'NT-RNA database path, used for RNA MSA search.',
)
_RFAM_DATABASE_PATH = flags.DEFINE_string(
    'rfam_database_path',
    '${DB_DIR}/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
    'Rfam database path, used for RNA MSA search.',
)
_RNA_CENTRAL_DATABASE_PATH = flags.DEFINE_string(
    'rna_central_database_path',
    '${DB_DIR}/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    'RNAcentral database path, used for RNA MSA search.',
)
_PDB_DATABASE_PATH = flags.DEFINE_string(
    'pdb_database_path',
    '${DB_DIR}/mmcif_files',
    'PDB database directory with mmCIF files path, used for template search.',
)
_SEQRES_DATABASE_PATH = flags.DEFINE_string(
    'seqres_database_path',
    '${DB_DIR}/pdb_seqres_2022_09_28.fasta',
    'PDB sequence database path, used for template search.',
)

# Number of CPUs to use for MSA tools.
_JACKHMMER_N_CPU = flags.DEFINE_integer(
    'jackhmmer_n_cpu',
    min(multiprocessing.cpu_count(), 8),
    'Number of CPUs to use for Jackhmmer. Default to min(cpu_count, 8). Going'
    ' beyond 8 CPUs provides very little additional speedup.',
)
_NHMMER_N_CPU = flags.DEFINE_integer(
    'nhmmer_n_cpu',
    min(multiprocessing.cpu_count(), 8),
    'Number of CPUs to use for Nhmmer. Default to min(cpu_count, 8). Going'
    ' beyond 8 CPUs provides very little additional speedup.',
)

# Template search configuration.
_MAX_TEMPLATE_DATE = flags.DEFINE_string(
    'max_template_date',
    '2021-09-30',  # By default, use the date from the AlphaFold 3 paper.
    'Maximum template release date to consider. Format: YYYY-MM-DD. All'
    ' templates released after this date will be ignored. Controls also whether'
    ' to allow use of model coordinates for a chemical component from the CCD'
    ' if RDKit conformer generation fails and the component does not have ideal'
    ' coordinates set. Only for components that have been released before this'
    ' date the model coordinates can be used as a fallback.',
)

_CONFORMER_MAX_ITERATIONS = flags.DEFINE_integer(
    'conformer_max_iterations',
    None,  # Default to RDKit default parameters value.
    'Optional override for maximum number of iterations to run for RDKit '
    'conformer search.',
)

# JAX inference performance tuning.
_JAX_COMPILATION_CACHE_DIR = flags.DEFINE_string(
    'jax_compilation_cache_dir',
    None,
    'Path to a directory for the JAX compilation cache.',
)
_GPU_DEVICE = flags.DEFINE_integer(
    'gpu_device',
    0,
    'Optional override for the GPU device to use for inference. Defaults to the'
    ' 1st GPU on the system. Useful on multi-GPU systems to pin each run to a'
    ' specific GPU.',
)
_BUCKETS = flags.DEFINE_list(
    'buckets',
    # pyformat: disable
    ['256', '512', '768', '1024', '1280', '1536', '2048', '2560', '3072',
     '3584', '4096', '4608', '5120'],
    # pyformat: enable
    'Strictly increasing order of token sizes for which to cache compilations.'
    ' For any input with more tokens than the largest bucket size, a new bucket'
    ' is created for exactly that number of tokens.',
)
_FLASH_ATTENTION_IMPLEMENTATION = flags.DEFINE_enum(
    'flash_attention_implementation',
    default='triton',
    enum_values=['triton', 'cudnn', 'xla'],
    help=(
        "Flash attention implementation to use. 'triton' and 'cudnn' uses a"
        ' Triton and cuDNN flash attention implementation, respectively. The'
        ' Triton kernel is fastest and has been tested more thoroughly. The'
        " Triton and cuDNN kernels require Ampere GPUs or later. 'xla' uses an"
        ' XLA attention implementation (no flash attention) and is portable'
        ' across GPU devices.'
    ),
)
_NUM_RECYCLES = flags.DEFINE_integer(
    'num_recycles',
    10,
    'Number of recycles to use during inference.',
    lower_bound=1,
)
_NUM_DIFFUSION_SAMPLES = flags.DEFINE_integer(
    'num_diffusion_samples',
    5,
    'Number of diffusion samples to generate.',
    lower_bound=1,
)
_NUM_SEEDS = flags.DEFINE_integer(
    'num_seeds',
    None,
    'Number of seeds to use for inference. If set, only a single seed must be'
    ' provided in the input JSON. AlphaFold 3 will then generate random seeds'
    ' in sequence, starting from the single seed specified in the input JSON.'
    ' The full input JSON produced by AlphaFold 3 will include the generated'
    ' random seeds. If not set, AlphaFold 3 will use the seeds as provided in'
    ' the input JSON.',
    lower_bound=1,
)

# Output controls.
_SAVE_EMBEDDINGS = flags.DEFINE_bool(
    'save_embeddings',
    False,
    'Whether to save the final trunk single and pair embeddings in the output.',
)
_FORCE_OUTPUT_DIR = flags.DEFINE_bool(
    'force_output_dir',
    False,
    'Whether to force the output directory to be used even if it already exists'
    ' and is non-empty. Useful to set this to True to run the data pipeline and'
    ' the inference separately, but use the same output directory.',
)

# Maximum number of MSA sequences (AF3_ReD).
_MAX_MSA = flags.DEFINE_integer(
    'max_msa',
    16384,
    'Maximum number of MSA size.',
    lower_bound=1,
)

# Repulsive bias (AF3_ReD).
_ATTRACT_REFERENCES = flags.DEFINE_string(
    'attract_references', None, 'Fixed attraction reference JSON manifest.')
_REPEL_REFERENCES = flags.DEFINE_string(
    'repel_references', None, 'Fixed repulsion reference JSON manifest.')
_ATTRACT_WEIGHT = flags.DEFINE_float(
    'attract_weight', 100., 'Dual attraction strength.', lower_bound=0.)
_REPEL_WEIGHT = flags.DEFINE_float(
    'repel_weight', 100., 'Dual repulsion strength.', lower_bound=0.)
_ATTRACT_SIGMA = flags.DEFINE_float(
    'attract_sigma', 2., 'Dual attraction Gaussian width in Angstroms.',
    lower_bound=.1)
_REPEL_SIGMA = flags.DEFINE_float(
    'repel_sigma', 2., 'Dual repulsion Gaussian width in Angstroms.',
    lower_bound=.1)
_REFERENCE_NORMALIZATION = flags.DEFINE_enum(
    'reference_normalization', 'mean', ['mean', 'sum'],
    'Normalize each fixed bank by its usable reference count, or sum.')
_REPULSION_REFERENCES = flags.DEFINE_string(
    'repulsion_references',
    None,
    'Path to a version-1 external-reference JSON manifest. These structures'
    ' provide fixed repulsion from the first seed; they do not become templates.'
    ' Relative mmcifPath values resolve against the manifest directory.',
)
_REPULSION_FROM_TEMPLATES = flags.DEFINE_bool(
    'repulsion_from_templates',
    False,
    'Also use every protein template present at inference as an independent'
    ' fixed repulsion reference from the first seed. Ordinary template'
    ' conditioning is preserved. May be combined with --repulsion_references.',
)
_REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH = flags.DEFINE_bool(
    'repulsion_allow_template_sequence_mismatch',
    False,
    'Allow intentional substitutions/nonstandard residues in template-derived'
    ' repulsion mappings. Requires --repulsion_from_templates=true.',
)
_BIAS_HISTORY = flags.DEFINE_bool(
    'bias_history',
    True,
    'Also repel from eligible predictions of earlier seeds (original AF3-ReD'
    ' behavior). Set false for fixed-reference-only repulsion.',
)
_FIT_ALL = flags.DEFINE_bool(
    'fit_all',
    True,
    'Whether to use all chains for computing the biasing forces. When True,'
    'all chains are used for the superimposition and RMSD calculation, and biasing'
    'forces are applied to all chains. When False, specify the chain IDs with'
    '--fit_chain. In ligand modes this selects participating protein atoms;'
    ' the chosen ligand still receives its energy gradient.',
)
_FIT_CHAIN = flags.DEFINE_list(
    'fit_chain',
    None,
    'List of chain IDs used for computing the biasing forces when --fit_all is'
    'False. Only the specified chains are used for the superimposition and RMSD'
    'calculation, and the biasing forces are applied only to those chains.'
    ' In ligand modes this selects protein participation, not a ligand force mask.',
)
_REPULSION_METRIC = flags.DEFINE_enum(
    'repulsion_metric',
    'ca_rmsd',
    ['ca_rmsd', 'bisymrmsd', 'lddt_pli', 'biSymRMSD'],
    'Repulsion metric; biSymRMSD is an alias for bisymrmsd.',
)
_REPULSION_LIGAND_CHAIN = flags.DEFINE_string(
    'repulsion_ligand_chain',
    None,
    'Query ligand chain for ligand metrics; required when selection is ambiguous.'
    ' Ligand-only options must retain their defaults with ca_rmsd.',
)
_REPULSION_MAX_SYMMETRIES = flags.DEFINE_integer(
    'repulsion_max_symmetries',
    4096,
    'Positive ligand symmetry enumeration cap; overflow skips the reference.'
    ' Must retain its default with ca_rmsd.',
    lower_bound=1,
)
_REPULSION_LDDT_SOFTNESS = flags.DEFINE_float(
    'repulsion_lddt_softness',
    0.1,
    'Positive finite LDDT-PLI guidance smoothing width in Angstroms.'
    ' Must retain its default with ca_rmsd.',
)

_POCKET_BIAS = flags.DEFINE_bool(
    'pocket_bias', False,
    'Enable ligand-defined, spatially tapered guidance for the selected metric.'
    ' Uses manifest references, completed-seed history, or both;'
    ' replaces C-alpha sequence smoothing.',
)
_POCKET_SOURCE = flags.DEFINE_enum(
    'pocket_source', 'reference', ['reference', 'noisy', 'combined'],
    'Pocket location: each reference ligand, current noisy protein/ligand, or'
    ' their smooth union. Moving weights are frozen within each gradient call.',
)
_POCKET_RADIUS = flags.DEFINE_float(
    'pocket_radius', 6.0,
    'Full-influence core radius in Angstroms; separate from --bias_sigma.',
    lower_bound=0.0,
)
_POCKET_FALLOFF = flags.DEFINE_float(
    'pocket_falloff', 4.0,
    'Positive Gaussian spatial falloff length in Angstroms outside the core.',
)

_N_SMOOTH = flags.DEFINE_integer(
    'n_smooth',
    10,
    'Integer specifying the number of neighboring residues to average the biasing forces.'
    'The averaging includes n residues on each side plus the residue itself (a total of'
    '2n + 1 residues). Used only by ca_rmsd; ligand energy gradients are not smoothed.',
    lower_bound=0,
)
_BIAS_SIGMA = flags.DEFINE_float(
    'bias_sigma',
    2.0,
    'Angstrom width of the ca_rmsd/bisymrmsd Gaussian potential; unused by lddt_pli.',
    lower_bound=0.1,
)
_BIAS_WEIGHT = flags.DEFINE_float(
    'bias_weight',
    100.0,
    'Strength of the selected metric energy (Gaussian or smooth LDDT-PLI).',
    lower_bound=0.0,
)
_BIAS_TMIN = flags.DEFINE_float(
    'bias_tmin',
    2.0,
    'Noise level threshold for applying biasing forces. When the noise level falls below'
    'this value, no biasing force is applied.',
    lower_bound=0.0,
)
_BIAS_RESTRICT = flags.DEFINE_bool(
    'bias_restrict',
    True,
    'Restrict admission of later generated history using the selected metric to'
    ' first-seed history anchors; does not gate current-sample biasing forces.',
)
_HISTORY_ADMISSION_METRIC = flags.DEFINE_enum(
    'history_admission_metric',
    'auto',
    ['auto', 'ca_rmsd', 'bisymrmsd'],
    'Completed-model history admission metric. auto selects BiSyRMSD for'
    ' BiSyRMSD guidance, otherwise legacy C-alpha admission. Explicit'
    ' bisymrmsd requires BiSyRMSD guidance; ca_rmsd retains the old policy.',
)
_BIAS_MODE = flags.DEFINE_string(
    'bias_mode',
    'repel',
    'Direction of the Gaussian bias force relative to the fixed reference bank.'
    ' repel pushes predictions away from the references (original AF3-ReD'
    ' behavior); attract pulls predictions toward them (sign-flipped update),'
    ' e.g. to amplify a discovered conformation or pose. Attraction uses fixed'
    ' references only and requires --bias_history=false.',
)
_ATTRACTION_POTENTIAL = flags.DEFINE_enum(
    'attraction_potential', 'gaussian', ['gaussian', 'pseudo_huber'],
    'Attraction potential; pseudo_huber requires bisymrmsd and an attraction'
    ' role. Repulsion remains Gaussian.',
)
_ATTRACTION_HUBER_DELTA = flags.DEFINE_float(
    'attraction_huber_delta', 1.0,
    'Positive finite dimensionless transition multiplier for pseudo_huber:'
    ' transition distance = multiplier * (sigma + diffusion noise level).'
    ' Unused for Gaussian attraction.',
)
_CUT_RMSD = flags.DEFINE_float(
    'cut_rmsd',
    0.5,
    'Strict RMSD cutoff (Å, selected history admission metric) relative to'
    ' first-seed anchors. 0.25 means 0.25 Å BiSyRMSD in BiSyRMSD mode, not'
    ' equivalent CA filtering. Only effective with --bias_restrict=true;'
    ' not a force cutoff.',
    lower_bound=0.0,
)
_PLDDT_MIN = flags.DEFINE_float(
    'plddt_min',
    60.0,
    'Strict pLDDT cutoff for generated history and each external manifest'
    ' reference independently. Manifest references are assumed AlphaFold'
    ' predictions with CA pLDDT in the B-factor field (finite 0..100).'
    ' Embedded templates are not confidence-filtered.',
    lower_bound=0.0,
)


def _validate_repulsion_options() -> str:
  """Validate before featurisation/setup and return the canonical metric name.

  Reject nondefault ligand-only options with C-alpha rather than silently
  accepting options that cannot influence the selected metric.
  """
  dual_enabled = dual_options.validate_flags(dict(
      attract_references=_ATTRACT_REFERENCES, repel_references=_REPEL_REFERENCES,
      attract_weight=_ATTRACT_WEIGHT, repel_weight=_REPEL_WEIGHT,
      attract_sigma=_ATTRACT_SIGMA, repel_sigma=_REPEL_SIGMA,
      reference_normalization=_REFERENCE_NORMALIZATION,
      repulsion_references=_REPULSION_REFERENCES,
      repulsion_from_templates=_REPULSION_FROM_TEMPLATES,
      bias_history=_BIAS_HISTORY, bias_mode=_BIAS_MODE,
      bias_weight=_BIAS_WEIGHT, bias_sigma=_BIAS_SIGMA,
  ))
  if any(value is not None for value in (
      _REPULSION_REFERENCES.value, _ATTRACT_REFERENCES.value,
      _REPEL_REFERENCES.value)):
    cutoff = _PLDDT_MIN.value
    if not np.isfinite(cutoff) or not 0. <= cutoff <= 100.:
      raise ValueError('--plddt_min must be finite in 0..100 for external references.')
  metric = _REPULSION_METRIC.value
  if metric == 'biSymRMSD':
    metric = 'bisymrmsd'
  if metric not in ('ca_rmsd', 'bisymrmsd', 'lddt_pli'):
    raise ValueError(f'Unknown --repulsion_metric: {metric!r}.')
  history_admission.resolve_metric(_HISTORY_ADMISSION_METRIC.value, metric)
  history_admission.validate_cutoff(_CUT_RMSD.value)
  if _BIAS_MODE.value not in ('repel', 'attract'):
    raise ValueError(f'Unknown --bias_mode: {_BIAS_MODE.value!r}.')
  potential = _ATTRACTION_POTENTIAL.value
  if potential not in ('gaussian', 'pseudo_huber'):
    raise ValueError(f'Unknown --attraction_potential: {potential!r}.')
  if potential == 'pseudo_huber':
    if metric != 'bisymrmsd':
      raise ValueError(
          '--attraction_potential=pseudo_huber requires --repulsion_metric=bisymrmsd.')
    has_attraction = (
        _ATTRACT_REFERENCES.value is not None
        if dual_enabled else _BIAS_MODE.value == 'attract')
    if not has_attraction:
      raise ValueError(
          'pseudo_huber requires an attraction role: use --bias_mode=attract'
          ' with --bias_history=false, or --attract_references in dual mode.')
    delta = _ATTRACTION_HUBER_DELTA.value
    if not np.isfinite(delta) or delta <= 0:
      raise ValueError('--attraction_huber_delta must be positive and finite.')
  if not dual_enabled and _BIAS_MODE.value == 'attract' and _BIAS_HISTORY.value:
    raise ValueError(
        '--bias_mode=attract requires --bias_history=false: attraction to a'
        ' run\'s own earlier seeds would collapse sampling onto the dominant'
        ' basin. Use fixed references (manifest and/or template-derived).'
    )
  chain = _REPULSION_LIGAND_CHAIN.value
  if chain is not None and (not isinstance(chain, str) or not chain.strip()):
    raise ValueError('--repulsion_ligand_chain must be a nonempty chain ID.')
  max_symmetries = _REPULSION_MAX_SYMMETRIES.value
  if (
      isinstance(max_symmetries, bool)
      or not isinstance(max_symmetries, (int, np.integer))
      or max_symmetries <= 0
  ):
    raise ValueError('--repulsion_max_symmetries must be a positive integer.')
  softness = _REPULSION_LDDT_SOFTNESS.value
  if not np.isfinite(softness) or softness <= 0:
    raise ValueError('--repulsion_lddt_softness must be positive and finite.')
  pocket_enabled = _POCKET_BIAS.value
  if _POCKET_SOURCE.value not in ('reference', 'noisy', 'combined'):
    raise ValueError('--pocket_source must be reference, noisy, or combined.')
  if not np.isfinite(_POCKET_RADIUS.value) or _POCKET_RADIUS.value < 0:
    raise ValueError('--pocket_radius must be finite and nonnegative.')
  if not np.isfinite(_POCKET_FALLOFF.value) or _POCKET_FALLOFF.value <= 0:
    raise ValueError('--pocket_falloff must be positive and finite.')
  if pocket_enabled and not dual_enabled:
    manifest = _REPULSION_REFERENCES.value
    if manifest is None and not _BIAS_HISTORY.value:
      raise ValueError(
          '--pocket_bias requires --repulsion_references when --bias_history=false.')
    if manifest is not None and (
        not isinstance(manifest, str) or not manifest.strip()):
      raise ValueError('--repulsion_references must be a nonempty manifest path.')
  if not pocket_enabled and (
      _POCKET_SOURCE.value != 'reference' or _POCKET_RADIUS.value != 6.0
      or _POCKET_FALLOFF.value != 4.0
  ):
    raise ValueError('Nondefault pocket options require --pocket_bias=true.')
  if metric == 'ca_rmsd' and not pocket_enabled and (
      chain is not None or max_symmetries != 4096 or softness != 0.1
  ):
    raise ValueError(
        'Nondefault ligand-only repulsion options require'
        ' --repulsion_metric=bisymrmsd, --repulsion_metric=lddt_pli,'
        ' or --pocket_bias=true.'
    )
  return metric


def _validate_exploration_options(metric):
  """Reject unsupported/ambiguous exploration declarations before model setup."""
  return exploration_options.parse_options(
      cluster_models=_CLUSTER_MODELS.value, cluster_k=_CLUSTER_K.value,
      sweep_bias_weights=_SWEEP_BIAS_WEIGHTS.value,
      sweep_bias_sigmas=_SWEEP_BIAS_SIGMAS.value,
      cluster_ligand_chain=_CLUSTER_LIGAND_CHAIN.value,
      cluster_pocket_radius=_CLUSTER_POCKET_RADIUS.value,
      cluster_pocket_falloff=_CLUSTER_POCKET_FALLOFF.value,
      cluster_memory_mb=_CLUSTER_MEMORY_MB.value,
      base_weight=_BIAS_WEIGHT.value, base_sigma=_BIAS_SIGMA.value,
      metric=metric,
      dual_enabled=(_ATTRACT_REFERENCES.value is not None
                    or _REPEL_REFERENCES.value is not None),
      save_embeddings=_SAVE_EMBEDDINGS.value,
      run_inference=_RUN_INFERENCE.value)


def _validate_geometry_quality_options():
  """Validate host-only annotation controls before any device/output setup."""
  options = geometry_quality.Options(
      ligand_chain=_GEOMETRY_QUALITY_LIGAND_CHAIN.value,
      bond_relative_tolerance=_GEOMETRY_QUALITY_BOND_TOLERANCE.value,
      angle_tolerance_degrees=_GEOMETRY_QUALITY_ANGLE_TOLERANCE.value,
      clash_scale=_GEOMETRY_QUALITY_CLASH_SCALE.value,
      protein_block_size=_GEOMETRY_QUALITY_BLOCK_SIZE.value)
  if not _GEOMETRY_QUALITY_LABELS.value:
    if options != geometry_quality.Options():
      raise ValueError('Nondefault geometry options require --geometry_quality_labels=true.')
    return None
  if not _RUN_INFERENCE.value:
    raise ValueError('--geometry_quality_labels requires inference; pipeline-only is unsupported.')
  selectors = {
      value for value in (
          options.ligand_chain, _CLUSTER_LIGAND_CHAIN.value,
          _REPULSION_LIGAND_CHAIN.value) if value is not None}
  if len(selectors) > 1:
    raise ValueError('Conflicting ligand selectors for geometry, clustering or repulsion.')
  # An existing explicit selector also disambiguates annotations, never vice versa.
  if options.ligand_chain is None and selectors:
    options = dataclasses.replace(options, ligand_chain=next(iter(selectors)))
  return options


def _select_geometry_quality_context(examples, fold_input, ccd, options):
  """Freeze the first valid prepared reference, or the first incomplete one."""
  first = None
  for example in examples:
    context = geometry_quality.make_context(example, fold_input, ccd, options)
    if context.reference_geometry_valid:
      return context
    if first is None:
      first = context
  if first is None:
    raise ValueError('Geometry annotations require at least one prepared example.')
  return first


def _collect_geometry_quality_annotations(
    results, collector, fold_input, folder, *, run_id, weight, sigma,
):
  """Retain only detached assessments/scalars; use ordinary writer filenames."""
  annotations = {}
  for result in results:
    assessments = result.geometry_quality_assessments
    if assessments is None or len(assessments) != len(result.inference_results):
      raise ValueError('Missing or inconsistent per-sample geometry assessments.')
    for sample, (inference, assessment) in enumerate(
        zip(result.inference_results, assessments, strict=True)):
      model_id = f'{run_id}:seed-{result.seed}:sample-{sample}'
      name = f'{fold_input.sanitised_name()}_seed-{result.seed}_sample-{sample}'
      structure = pathlib.Path(folder) / f'seed-{result.seed}_sample-{sample}' / f'{name}_model.cif'
      if not structure.is_file():
        raise FileNotFoundError(f'Ordinary structure output is missing: {structure}')
      ranking = float(inference.metadata.get('ranking_score', float('nan')))
      annotations[model_id] = collector.add(
          model_id, assessment, run_id=run_id,
          seed=int(result.seed), sample=sample,
          bias_weight=float(weight), bias_sigma=float(sigma),
          structure_path=str(structure),
          ranking_score=ranking if np.isfinite(ranking) else None)
  return annotations


def make_model_config(
    *,
    flash_attention_implementation: attention.Implementation = 'triton',
    num_diffusion_samples: int = 5,
    n_smooth: int = 10,
    bias_sigma: float = 2.0,
    bias_weight: float = 100.0,
    bias_tmin: float = 2.0,
    bias_restrict: bool = True,
    cut_rmsd: float = 0.5,
    num_recycles: int = 10,
    return_embeddings: bool = False,
    repulsion_metric: str = 'ca_rmsd',
    repulsion_lddt_softness: float = 0.1,
    pocket_bias_enabled: bool = False,
    pocket_source: str = 'reference',
    pocket_radius: float = 6.0,
    pocket_falloff: float = 4.0,
    bias_mode: str = 'repel',
    return_cluster_features: bool = False,
    attraction_potential: str = 'gaussian',
    attraction_huber_delta: float = 1.0,
) -> model.Model.Config:
  """Returns a model config with some defaults overridden."""
  if repulsion_metric == 'biSymRMSD':
    repulsion_metric = 'bisymrmsd'
  if repulsion_metric not in ('ca_rmsd', 'bisymrmsd', 'lddt_pli'):
    raise ValueError(f'Unknown repulsion metric: {repulsion_metric!r}.')
  if bias_mode not in ('repel', 'attract'):
    raise ValueError(f'Unknown bias mode: {bias_mode!r}.')
  if attraction_potential not in ('gaussian', 'pseudo_huber'):
    raise ValueError(f'Unknown attraction_potential: {attraction_potential!r}.')
  if attraction_potential == 'pseudo_huber':
    if repulsion_metric != 'bisymrmsd':
      raise ValueError('pseudo_huber attraction requires repulsion_metric=bisymrmsd.')
    if not np.isfinite(attraction_huber_delta) or attraction_huber_delta <= 0:
      raise ValueError('attraction_huber_delta must be positive and finite.')
  # A config has no reference payload. Role validation belongs to the CLI and
  # sampler, where a dual attraction bank is distinguishable from repel-only.
  if not np.isfinite(repulsion_lddt_softness) or repulsion_lddt_softness <= 0:
    raise ValueError('repulsion_lddt_softness must be positive and finite.')
  if pocket_source not in ('reference', 'noisy', 'combined'):
    raise ValueError('pocket_source must be reference, noisy, or combined.')
  if not np.isfinite(pocket_radius) or pocket_radius < 0:
    raise ValueError('pocket_radius must be finite and nonnegative.')
  if not np.isfinite(pocket_falloff) or pocket_falloff <= 0:
    raise ValueError('pocket_falloff must be positive and finite.')
  config = model.Model.Config()
  config.global_config.flash_attention_implementation = (
      flash_attention_implementation
  )
  config.heads.diffusion.eval.num_samples = num_diffusion_samples
  config.n_smooth = n_smooth
  config.bias_sigma = bias_sigma
  config.bias_weight = bias_weight
  config.bias_tmin = bias_tmin
  config.bias_restrict = bias_restrict
  config.cut_rmsd = cut_rmsd
  config.num_recycles = num_recycles
  config.return_embeddings = return_embeddings
  config.return_cluster_features = return_cluster_features
  config.repulsion_metric = repulsion_metric
  config.repulsion_lddt_softness = repulsion_lddt_softness
  config.pocket_bias_enabled = pocket_bias_enabled
  config.pocket_source = pocket_source
  config.pocket_radius = pocket_radius
  config.pocket_falloff = pocket_falloff
  config.bias_mode = bias_mode
  config.attraction_potential = attraction_potential
  config.attraction_huber_delta = attraction_huber_delta
  return config


class ModelRunner:
  """Helper class to run structure prediction stages."""

  def __init__(
      self,
      config: model.Model.Config,
      device: jax.Device,
      model_dir: pathlib.Path,
  ):
    self._model_config = config
    self._device = device
    self._model_dir = model_dir

  @functools.cached_property
  def model_params(self) -> hk.Params:
    """Loads model parameters from the model directory."""
    return params.get_model_haiku_params(model_dir=self._model_dir)

  def with_bias(self, weight, sigma):
    """Separate static guidance config/JIT, shared immutable parameter object."""
    config = copy.deepcopy(self._model_config)
    config.bias_weight, config.bias_sigma = weight, sigma
    runner = type(self)(config=config, device=self._device, model_dir=self._model_dir)
    runner.__dict__['model_params'] = self.model_params
    return runner

  @functools.cached_property
  def _model(
      self,
  ) -> Callable[[jnp.ndarray, features.BatchDict], model.ModelResult]:
    """Loads model parameters and returns a jitted model forward pass."""

    # AF3_ReD
    #@hk.transform
    #def forward_fn(batch):
    #  return model.Model(self._model_config)(batch)
    @hk.transform
    def forward_fn(
        batch, bias_positions, bias_mask, fit_mask,
        bias_residue_mask=None, history_anchor_mask=None,
        reference_atom_mask=None, ligand_metric_context=None,
        pocket_reference_weights=None, dual_reference_sets=None,
        pose_cluster_context=None,
    ):
      ligand_kwargs = {}
      if (self._model_config.repulsion_metric != 'ca_rmsd'
          or getattr(self._model_config, 'pocket_bias_enabled', False)):
        ligand_kwargs = dict(
            reference_atom_mask=reference_atom_mask,
            ligand_metric_context=ligand_metric_context,
        )
      if getattr(self._model_config, 'pocket_bias_enabled', False):
        ligand_kwargs['pocket_reference_weights'] = pocket_reference_weights
      if dual_reference_sets is not None:
        ligand_kwargs['dual_reference_sets'] = dual_reference_sets
      if getattr(self._model_config, 'return_cluster_features', False):
        ligand_kwargs['pose_cluster_context'] = pose_cluster_context
      return model.Model(self._model_config)(
          batch, bias_positions=bias_positions, bias_mask=bias_mask,
          fit_mask=fit_mask, bias_residue_mask=bias_residue_mask,
          history_anchor_mask=history_anchor_mask,
          **ligand_kwargs,
      )

    return functools.partial(
        jax.jit(forward_fn.apply, device=self._device), self.model_params
    )

  # AF3_ReD
  #def run_inference(
  #    self, featurised_example: features.BatchDict, rng_key: jnp.ndarray
  #) -> model.ModelResult:
  def run_inference(
      self, featurised_example: features.BatchDict, rng_key: jnp.ndarray,
      bias_positions: jnp.ndarray, bias_mask: jnp.ndarray,
      fit_mask: jnp.ndarray, bias_residue_mask: jnp.ndarray | None = None,
      history_anchor_mask: jnp.ndarray | None = None,
      reference_atom_mask: jnp.ndarray | None = None,
      ligand_metric_context: dict[str, jnp.ndarray] | None = None,
      pocket_reference_weights: jnp.ndarray | None = None,
      dual_reference_sets: tuple | None = None,
      pose_cluster_context: dict | None = None,
  ) -> model.ModelResult:
    """Computes a forward pass of the model on a featurised example."""
    featurised_example = jax.device_put(
        jax.tree_util.tree_map(
            jnp.asarray, utils.remove_invalidly_typed_feats(featurised_example)
        ),
        self._device,
    )

    # AF3_ReD
    #result = self._model(rng_key, featurised_example)
    ligand_kwargs = {}
    if reference_atom_mask is not None or ligand_metric_context is not None:
      ligand_kwargs = dict(
          reference_atom_mask=reference_atom_mask,
          ligand_metric_context=ligand_metric_context,
      )
    if pocket_reference_weights is not None:
      ligand_kwargs['pocket_reference_weights'] = pocket_reference_weights
    if dual_reference_sets is not None:
      ligand_kwargs['dual_reference_sets'] = dual_reference_sets
    if pose_cluster_context is not None:
      ligand_kwargs['pose_cluster_context'] = pose_cluster_context
    result = self._model(
        rng_key, featurised_example, bias_positions, bias_mask, fit_mask,
        bias_residue_mask, history_anchor_mask,
        **ligand_kwargs,
    )
    result = jax.tree.map(np.asarray, result)
    result = jax.tree.map(
        lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x,
        result,
    )
    result = dict(result)
    if dual_reference_sets is not None:
      dual_options.print_updates(result)
    identifier = self.model_params['__meta__']['__identifier__'].tobytes()
    result['__identifier__'] = identifier
    return result

  def extract_inference_results_and_maybe_embeddings(
      self,
      batch: features.BatchDict,
      result: model.ModelResult,
      target_name: str,
  ) -> tuple[list[model.InferenceResult], dict[str, np.ndarray] | None]:
    """Extracts inference results and embeddings (if set) from model outputs."""
    inference_results = list(
        model.Model.get_inference_result(
            batch=batch, result=result, target_name=target_name
        )
    )
    num_tokens = len(inference_results[0].metadata['token_chain_ids'])
    embeddings = {}
    if 'single_embeddings' in result:
      embeddings['single_embeddings'] = result['single_embeddings'][:num_tokens]
    if 'pair_embeddings' in result:
      embeddings['pair_embeddings'] = result['pair_embeddings'][
          :num_tokens, :num_tokens
      ]
    return inference_results, embeddings or None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ResultsForSeed:
  """Stores the inference results (diffusion samples) for a single seed.

  Attributes:
    seed: The seed used to generate the samples.
    inference_results: The inference results, one per sample.
    full_fold_input: The fold input that must also include the results of
      running the data pipeline - MSA and templates.
    embeddings: The final trunk single and pair embeddings, if requested.
    repulsion_diagnostics: Ligand reference load, score and admission records.
  """

  seed: int
  inference_results: Sequence[model.InferenceResult]
  full_fold_input: folding_input.Input
  embeddings: dict[str, np.ndarray] | None = None
  repulsion_diagnostics: list[dict[str, object]] | None = None
  pose_cluster_features: dict[str, np.ndarray] | None = None
  pose_cluster_ligand_chain: str | None = None
  pose_cluster_layout: str | None = None
  geometry_quality_assessments: Sequence[dict] | None = None

def predict_structure(
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    pose_cluster_options: dict | None = None,
    featurised_examples: Sequence | None = None,
    geometry_quality_options: geometry_quality.Options | None = None,
    geometry_quality_context: geometry_quality.Context | None = None,
) -> Sequence[ResultsForSeed]:
  """Runs the full inference pipeline to predict structures for each seed."""

  if (
      _REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH.value
      and not _REPULSION_FROM_TEMPLATES.value
  ):
    raise ValueError(
        '--repulsion_allow_template_sequence_mismatch requires'
        ' --repulsion_from_templates=true.'
    )
  metric = _validate_repulsion_options()
  admission_metric = history_admission.resolve_metric(
      _HISTORY_ADMISSION_METRIC.value, metric)
  if _ATTRACT_REFERENCES.value is not None or _REPEL_REFERENCES.value is not None:
    print('Generated-history admission disabled (dual fixed-reference mode).')
  elif _BIAS_HISTORY.value:
    print(f'Generated-history admission: metric={admission_metric};'
          f' restrict={_BIAS_RESTRICT.value}; strict cutoff={_CUT_RMSD.value:g} Å;'
          ' completed models to active first-seed anchors only, not a force gate.')
  else:
    print('Generated-history admission disabled (--bias_history=false).')
  print(f'Featurising data with {len(fold_input.rng_seeds)} seed(s)...')
  featurisation_start_time = time.time()
  ccd = chemical_components.cached_ccd(user_ccd=fold_input.user_ccd)
  max_msa = _MAX_MSA.value
  if featurised_examples is None:
    featurised_examples = featurisation.featurise_input(
        fold_input=fold_input,
        buckets=buckets,
        ccd=ccd,
        verbose=True,
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        max_msa=max_msa,
    )
  if len(featurised_examples) != len(fold_input.rng_seeds):
    raise ValueError('Prepared features must match the requested seed count.')
  if geometry_quality_options is not None and geometry_quality_context is None:
    geometry_quality_context = _select_geometry_quality_context(
        featurised_examples, fold_input, ccd, geometry_quality_options)
  print(
      f'Featurising data with {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - featurisation_start_time:.2f} seconds.'
  )
  print(
      'Running model inference and extracting output structure samples with'
      f' {len(fold_input.rng_seeds)} seed(s)...'
  )
  all_inference_start_time = time.time()
  all_inference_results = []

  # AF3_ReD
  mask_position = 0
  bias_positions_list = []
  num_samples = model_runner._model_config.heads.diffusion.eval.num_samples
  num_seeds = len(fold_input.rng_seeds)
  dual_enabled = (
      _ATTRACT_REFERENCES.value is not None or _REPEL_REFERENCES.value is not None
  )
  max_structures = 0 if dual_enabled else num_samples * (num_seeds - 1)
  bias_mask = jnp.zeros((max_structures,), dtype=jnp.bool_)
  fit_all = _FIT_ALL.value
  fit_chain = _FIT_CHAIN.value
  ca_plddt_min = _PLDDT_MIN.value
  use_external_bank = (
      _REPULSION_REFERENCES.value is not None
      or _REPULSION_FROM_TEMPLATES.value
      or not _BIAS_HISTORY.value
  )
  reference_bank = None
  cluster_layout = None

  for seed_index, (seed, example) in enumerate(
      zip(fold_input.rng_seeds, featurised_examples, strict=True)
  ):
    print(f'Running model inference with seed {seed}...')
    inference_start_time = time.time()
    rng_key = jax.random.PRNGKey(seed)
    repulsion_diagnostics = None
    cluster_kwargs = {}
    cluster_chain = None
    if pose_cluster_options is not None:
      signature = clustering_features.layout_signature(example)
      if cluster_layout is not None and signature != cluster_layout:
        raise ValueError('Clustering atom layout changed between seeds.')
      cluster_layout = signature
      context = clustering_features.make_context(
          example, fold_input, **pose_cluster_options)
      cluster_chain = str(example['token_atoms_layout'].item().chain_id.flat[
          int(context['ligand_atom_indices'][0])])
      cluster_kwargs['pose_cluster_context'] = context

    if dual_enabled:
      fit_mask = bias.create_fit_mask(
          example, fit_all, fit_chain, bias.init_plddt_mask(example)
      )
      diagnostic_start = (
          len(reference_bank.diagnostics) if reference_bank is not None else 0
      )
      if reference_bank is None:
        reference_bank = dual_references.DualReferenceBank.create(
            example, fold_input=fold_input, ccd=ccd, metric=metric,
            num_seeds=num_seeds, num_samples=num_samples, fit_mask=fit_mask,
            attract_manifest=_ATTRACT_REFERENCES.value,
            repel_manifest=_REPEL_REFERENCES.value,
            attract_weight=_ATTRACT_WEIGHT.value, repel_weight=_REPEL_WEIGHT.value,
            attract_sigma=_ATTRACT_SIGMA.value, repel_sigma=_REPEL_SIGMA.value,
            normalization=_REFERENCE_NORMALIZATION.value,
            pocket_enabled=_POCKET_BIAS.value,
            ligand_chain=_REPULSION_LIGAND_CHAIN.value,
            max_symmetries=_REPULSION_MAX_SYMMETRIES.value,
            softness=_REPULSION_LDDT_SOFTNESS.value,
            source=_POCKET_SOURCE.value, radius=_POCKET_RADIUS.value,
            falloff=_POCKET_FALLOFF.value,
            plddt_min=ca_plddt_min,
        )
        for role, count, weight in zip(
            reference_bank.roles, reference_bank.normalization_counts,
            reference_bank.weights, strict=True):
          print(f'Dual reference bank {role}: {count} available reference(s);'
                f' effective weight={weight:g};'
                f' normalization={_REFERENCE_NORMALIZATION.value}.')
      reference_bank.validate_layout(example)
      bank_state = reference_bank.state_diagnostic(seed, phase='before_sampling')
      result = model_runner.run_inference(
          example, rng_key,
          jnp.zeros((0, *example['pred_dense_atom_mask'].shape, 3),
                    dtype=jnp.float32),
          jnp.zeros((0,), dtype=jnp.bool_), fit_mask,
          dual_reference_sets=reference_bank.payload(),
          **cluster_kwargs,
      )
      repulsion_diagnostics = [
          bank_state, *reference_bank.diagnostics[diagnostic_start:],
          *reference_bank.diagnose_seed(result, seed),
          *dual_options.update_records(result, seed=seed),
      ]
    elif _POCKET_BIAS.value:
      fit_mask = bias.create_fit_mask(
          example, fit_all, fit_chain, bias.init_plddt_mask(example)
      )
      diagnostic_start = (
          len(reference_bank.diagnostics) if reference_bank is not None else 0
      )
      if reference_bank is None:
        reference_bank = pocket_references.PocketRepulsionBank.create(
            example, fold_input=fold_input, ccd=ccd, metric=metric,
            num_seeds=num_seeds, num_samples=num_samples, fit_mask=fit_mask,
            manifest_path=_REPULSION_REFERENCES.value,
            from_templates=_REPULSION_FROM_TEMPLATES.value,
            allow_template_sequence_mismatch=(
                _REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH.value
            ),
            history_enabled=_BIAS_HISTORY.value,
            ligand_chain=_REPULSION_LIGAND_CHAIN.value,
            max_symmetries=_REPULSION_MAX_SYMMETRIES.value,
            softness=_REPULSION_LDDT_SOFTNESS.value,
            history_admission_metric=_HISTORY_ADMISSION_METRIC.value,
            history_admission_restrict=_BIAS_RESTRICT.value,
            history_admission_cutoff=_CUT_RMSD.value,
            source=_POCKET_SOURCE.value, radius=_POCKET_RADIUS.value,
            falloff=_POCKET_FALLOFF.value,
            **({'plddt_min': ca_plddt_min}
               if _REPULSION_REFERENCES.value is not None else {}),
        )
        print('Pocket guidance enabled: source=' + _POCKET_SOURCE.value
              + '; n_smooth is unused (spatial taper replaces sequence smoothing).')
      reference_bank.validate_layout(example)
      bank_state = reference_bank.state_diagnostic(seed, phase='before_sampling')
      result = model_runner.run_inference(
          example, rng_key, jnp.asarray(reference_bank.positions),
          jnp.asarray(reference_bank.active), fit_mask,
          bias_residue_mask=jnp.asarray(reference_bank.residue_mask),
          history_anchor_mask=jnp.asarray(reference_bank.history_anchor_mask),
          reference_atom_mask=jnp.asarray(reference_bank.atom_mask),
          ligand_metric_context=reference_bank.context,
          pocket_reference_weights=jnp.asarray(reference_bank.reference_weights),
          **cluster_kwargs,
      )
      scores = reference_bank.diagnose_seed(result, seed)
      if seed_index == 0:
        plddt_mask = bias.create_plddt_mask(example, result, ca_plddt_min)
      reference_bank.add_seed(result, plddt_mask, seed=seed)
      repulsion_diagnostics = [
          bank_state, *reference_bank.diagnostics[diagnostic_start:], *scores,
          reference_bank.state_diagnostic(seed, phase='after_admission'),
      ]
    elif metric != 'ca_rmsd':
      # Ligand metrics always use the atom-aware bank, including history-only
      # runs and empty/all-skipped fixed banks. Fit selection remains separate
      # from first-seed confidence and never masks the ligand energy gradient.
      fit_mask = bias.create_fit_mask(
          example, fit_all, fit_chain, bias.init_plddt_mask(example)
      )
      diagnostic_start = (
          len(reference_bank.diagnostics) if reference_bank is not None else 0
      )
      if reference_bank is None:
        reference_bank = ligand_references.LigandRepulsionBank.create(
            example, fold_input=fold_input, ccd=ccd, metric=metric,
            num_seeds=num_seeds, num_samples=num_samples, fit_mask=fit_mask,
            manifest_path=_REPULSION_REFERENCES.value,
            from_templates=_REPULSION_FROM_TEMPLATES.value,
            allow_template_sequence_mismatch=(
                _REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH.value
            ),
            history_enabled=_BIAS_HISTORY.value,
            ligand_chain=_REPULSION_LIGAND_CHAIN.value,
            max_symmetries=_REPULSION_MAX_SYMMETRIES.value,
            softness=_REPULSION_LDDT_SOFTNESS.value,
            history_admission_metric=_HISTORY_ADMISSION_METRIC.value,
            history_admission_restrict=_BIAS_RESTRICT.value,
            history_admission_cutoff=_CUT_RMSD.value,
            **({'plddt_min': ca_plddt_min}
               if _REPULSION_REFERENCES.value is not None else {}),
        )
      reference_bank.validate_layout(example)
      result = model_runner.run_inference(
          example, rng_key, jnp.asarray(reference_bank.positions),
          jnp.asarray(reference_bank.active), fit_mask,
          bias_residue_mask=jnp.asarray(reference_bank.residue_mask),
          history_anchor_mask=jnp.asarray(reference_bank.history_anchor_mask),
          reference_atom_mask=jnp.asarray(reference_bank.atom_mask),
          ligand_metric_context=reference_bank.context,
          **cluster_kwargs,
      )
      # Score against the pre-admission bank: never compare a sample to itself.
      scores = reference_bank.diagnose_seed(result, seed)
      if seed_index == 0:
        plddt_mask = bias.create_plddt_mask(example, result, ca_plddt_min)
      reference_bank.add_seed(result, plddt_mask, seed=seed)
      repulsion_diagnostics = [
          *reference_bank.diagnostics[diagnostic_start:], *scores
      ]
    elif use_external_bank:
      # Each manifest reference uses its OWN CA confidence, not this run's.
      # Manifest B factors are assumed pLDDT; embedded templates remain unfiltered.
      fit_mask = bias.create_fit_mask(
          example, fit_all, fit_chain, bias.init_plddt_mask(example)
      )
      if reference_bank is None:
        fixed = None
        if _REPULSION_REFERENCES.value is not None:
          fixed = external_references.load_external_references(
              _REPULSION_REFERENCES.value, example, fold_input,
              plddt_min=ca_plddt_min,
          )
        if _REPULSION_FROM_TEMPLATES.value:
          template_fixed = external_references.load_template_references(
              example, fold_input,
              allow_sequence_mismatch=(
                  _REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH.value
              ),
          )
          fixed = external_references.combine_references(fixed, template_fixed)
        reference_bank = repulsion_bank.RepulsionBank.create(
            example, num_seeds=num_seeds, num_samples=num_samples,
            fit_mask=fit_mask, external=fixed,
            history_enabled=_BIAS_HISTORY.value,
        )
        reference_bank.diagnostics = list(getattr(fixed, 'diagnostics', ()))
        if fixed is not None:
          for name, coverage in zip(
              fixed.names, fixed.residue_mask, strict=True
          ):
            print(
                f'External repulsion reference {name!r}:'
                f' {np.count_nonzero(coverage & np.any(fit_mask, axis=1))}'
                ' mapped fitting CA residues.'
            )
      reference_bank.validate_layout(example)
      result = model_runner.run_inference(
          example, rng_key, jnp.asarray(reference_bank.positions),
          jnp.asarray(reference_bank.active), fit_mask,
          bias_residue_mask=jnp.asarray(reference_bank.residue_mask),
          history_anchor_mask=jnp.asarray(reference_bank.history_anchor_mask),
          **cluster_kwargs,
      )
      if seed_index == 0:
        plddt_mask = bias.create_plddt_mask(example, result, ca_plddt_min)
      reference_bank.add_seed(result, plddt_mask)
      repulsion_diagnostics = list(reference_bank.diagnostics)
    else:
      # Preserve the original history-only path when no new options are used.
      if not bias_positions_list:
        plddt_mask = bias.init_plddt_mask(example)
      bias_positions = bias.create_bias_positions(
          example, bias_positions_list, max_structures
      )
      fit_mask = bias.create_fit_mask(
          example, fit_all, fit_chain, plddt_mask
      )
      result = model_runner.run_inference(
          example, rng_key, bias_positions, bias_mask, fit_mask,
          **cluster_kwargs,
      )
      if not bias_positions_list:
        plddt_mask = bias.create_plddt_mask(
            example, result, ca_plddt_min
        )
      # There is no subsequent seed that could use the final predictions.
      if seed_index < num_seeds - 1:
        bias_positions_list, bias_mask = bias.update_bias_positions_and_mask(
            bias_positions_list, bias_mask, result, num_samples, mask_position
        )
        mask_position += 1

    print(
        f'Running model inference with seed {seed} took'
        f' {time.time() - inference_start_time:.2f} seconds.'
    )
    assessments = None
    if geometry_quality_options is not None:
      # Final dense diffusion output only. Nothing is forwarded to model/JIT,
      # reference/history admission, confidence features, ranking or selection.
      positions = np.asarray(jax.device_get(
          result['diffusion_samples']['atom_positions']))
      if positions.ndim < 1 or positions.shape[0] != num_samples:
        raise ValueError('Geometry output sample axis does not match requested samples.')
      assessments = [
          geometry_quality.evaluate(geometry_quality_context, sample, example=example)
          for sample in positions]
      del positions
    print(f'Extracting inference results with seed {seed}...')
    extract_structures = time.time()
    inference_results, embeddings = (
        model_runner.extract_inference_results_and_maybe_embeddings(
            batch=example, result=result, target_name=fold_input.name
        )
    )
    print(
        f'Extracting {len(inference_results)} inference samples with'
        f' seed {seed} took {time.time() - extract_structures:.2f} seconds.'
    )
    compact_features = None
    if pose_cluster_options is not None:
      keys = ('pose_cluster_features', 'pose_cluster_valid', 'pose_cluster_reason')
      if any(key not in result for key in keys):
        raise RuntimeError('Model did not return requested confidence-head pose features.')
      compact_features = {key: np.asarray(result[key]) for key in keys}
      vectors = compact_features['pose_cluster_features']
      valid = compact_features['pose_cluster_valid']
      reasons = compact_features['pose_cluster_reason']
      if (vectors.ndim != 2 or vectors.shape[0] != num_samples or not vectors.shape[1]
          or vectors.dtype.kind not in 'fiu'
          or valid.shape != (num_samples,) or valid.dtype.kind != 'b'
          or reasons.shape != (num_samples,) or reasons.dtype.kind not in 'iu'
          or np.any(reasons < 0) or np.any(valid & (reasons != 0))):
        raise ValueError('Malformed sample-specific pose feature output.')

    all_inference_results.append(
        ResultsForSeed(
            seed=seed,
            inference_results=inference_results,
            full_fold_input=fold_input,
            embeddings=embeddings,
            repulsion_diagnostics=repulsion_diagnostics,
            pose_cluster_features=compact_features,
            pose_cluster_ligand_chain=cluster_chain,
            pose_cluster_layout=cluster_layout,
            geometry_quality_assessments=assessments,
        )
    )
  print(
      'Running model inference and extracting output structures with'
      f' {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - all_inference_start_time:.2f} seconds.'
  )
  return all_inference_results


def write_fold_input_json(
    fold_input: folding_input.Input,
    output_dir: os.PathLike[str] | str,
) -> None:
  """Writes the input JSON to the output directory."""
  os.makedirs(output_dir, exist_ok=True)
  path = os.path.join(output_dir, f'{fold_input.sanitised_name()}_data.json')
  print(f'Writing model input JSON to {path}')
  with open(path, 'wt') as f:
    f.write(fold_input.to_json())


def write_outputs(
    all_inference_results: Sequence[ResultsForSeed],
    output_dir: os.PathLike[str] | str,
    job_name: str,
) -> None:
  """Writes outputs to the specified output directory."""
  ranking_scores = []
  max_ranking_score = None
  max_ranking_result = None

  output_terms = (
      pathlib.Path(alphafold3.cpp.__file__).parent / 'OUTPUT_TERMS_OF_USE.md'
  ).read_text()

  os.makedirs(output_dir, exist_ok=True)
  for results_for_seed in all_inference_results:
    seed = results_for_seed.seed
    if results_for_seed.repulsion_diagnostics is not None:
      path = os.path.join(
          output_dir, f'{job_name}_seed-{seed}_repulsion_diagnostics.json'
      )
      with open(path, 'wt') as f:
        json.dump(results_for_seed.repulsion_diagnostics, f, indent=2, allow_nan=False)
        f.write('\n')
    for sample_idx, result in enumerate(results_for_seed.inference_results):
      sample_dir = os.path.join(output_dir, f'seed-{seed}_sample-{sample_idx}')
      os.makedirs(sample_dir, exist_ok=True)
      post_processing.write_output(
          inference_result=result,
          output_dir=sample_dir,
          name=f'{job_name}_seed-{seed}_sample-{sample_idx}',
      )
      ranking_score = float(result.metadata['ranking_score'])
      ranking_scores.append((seed, sample_idx, ranking_score))
      if max_ranking_score is None or ranking_score > max_ranking_score:
        max_ranking_score = ranking_score
        max_ranking_result = result

    if embeddings := results_for_seed.embeddings:
      embeddings_dir = os.path.join(output_dir, f'seed-{seed}_embeddings')
      os.makedirs(embeddings_dir, exist_ok=True)
      post_processing.write_embeddings(
          embeddings=embeddings,
          output_dir=embeddings_dir,
          name=f'{job_name}_seed-{seed}',
      )

  if max_ranking_result is not None:  # True iff ranking_scores non-empty.
    post_processing.write_output(
        inference_result=max_ranking_result,
        output_dir=output_dir,
        # The output terms of use are the same for all seeds/samples.
        terms_of_use=output_terms,
        name=job_name,
    )
    # Save csv of ranking scores with seeds and sample indices, to allow easier
    # comparison of ranking scores across different runs.
    with open(
        os.path.join(output_dir, f'{job_name}_ranking_scores.csv'), 'wt'
    ) as f:
      writer = csv.writer(f)
      writer.writerow(['seed', 'sample', 'ranking_score'])
      writer.writerows(ranking_scores)


def replace_db_dir(path_with_db_dir: str, db_dirs: Sequence[str]) -> str:
  """Replaces the DB_DIR placeholder in a path with the given DB_DIR."""
  template = string.Template(path_with_db_dir)
  if 'DB_DIR' in template.get_identifiers():
    for db_dir in db_dirs:
      path = template.substitute(DB_DIR=db_dir)
      if os.path.exists(path):
        return path
    raise FileNotFoundError(
        f'{path_with_db_dir} with ${{DB_DIR}} not found in any of {db_dirs}.'
    )
  if not os.path.exists(path_with_db_dir):
    raise FileNotFoundError(f'{path_with_db_dir} does not exist.')
  return path_with_db_dir


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: None,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
    exploration: exploration_options.Options | None = None,
    geometry_quality_options: geometry_quality.Options | None = None,
) -> folding_input.Input:
  ...


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: ModelRunner,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
    exploration: exploration_options.Options | None = None,
    geometry_quality_options: geometry_quality.Options | None = None,
) -> Sequence[ResultsForSeed] | dict:
  ...


def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: ModelRunner | None,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
    exploration: exploration_options.Options | None = None,
    geometry_quality_options: geometry_quality.Options | None = None,
) -> folding_input.Input | Sequence[ResultsForSeed] | dict:
  """Runs data pipeline and/or inference on a single fold input.

  Args:
    fold_input: Fold input to process.
    data_pipeline_config: Data pipeline config to use. If None, skip the data
      pipeline.
    model_runner: Model runner to use. If None, skip inference.
    output_dir: Output directory to write to.
    buckets: Bucket sizes to pad the data to, to avoid excessive re-compilation
      of the model. If None, calculate the appropriate bucket size from the
      number of tokens. If not None, must be a sequence of at least one integer,
      in strictly increasing order. Will raise an error if the number of tokens
      is more than the largest bucket size.
    ref_max_modified_date: Optional maximum date that controls whether to allow
      use of model coordinates for a chemical component from the CCD if RDKit
      conformer generation fails and the component does not have ideal
      coordinates set. Only for components that have been released before this
      date the model coordinates can be used as a fallback.
    conformer_max_iterations: Optional override for maximum number of iterations
      to run for RDKit conformer search.
    force_output_dir: If True, do not create a new output directory even if the
      existing one is non-empty. Instead use the existing output directory and
      potentially overwrite existing files. If False, create a new timestamped
      output directory instead if the existing one is non-empty.

  Returns:
    The processed fold input, or the inference results for each seed.

  Raises:
    ValueError: If the fold input has no chains.
  """
  print(f'\nRunning fold job {fold_input.name}...')

  if not fold_input.chains:
    raise ValueError('Fold input has no chains.')
  if geometry_quality_options is not None and model_runner is None:
    raise ValueError('Geometry annotations require inference.')
  if exploration is not None:
    if model_runner is None:
      raise ValueError('Exploration requires inference.')
    exploration.workload(
        len(fold_input.rng_seeds),
        model_runner._model_config.heads.diffusion.eval.num_samples)

  if (
      not force_output_dir
      and os.path.exists(output_dir)
      and os.listdir(output_dir)
  ):
    new_output_dir = (
        f'{output_dir}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    print(
        f'Output will be written in {new_output_dir} since {output_dir} is'
        ' non-empty.'
    )
    output_dir = new_output_dir
  else:
    print(f'Output will be written in {output_dir}')

  if force_output_dir:
    # Invalidate old exploration metadata before any query/structure overwrite,
    # including a new ordinary (non-clustering or pipeline-only) invocation.
    # Failed replacement runs must never leave selectable stale memberships.
    for name in ('cluster_memberships.csv', 'cluster_representatives.json',
                 'exploration_manifest.json', 'geometry_quality.csv',
                 'geometry_quality.json'):
      (pathlib.Path(output_dir) / name).unlink(missing_ok=True)

  if data_pipeline_config is None:
    print('Skipping data pipeline...')
  else:
    print('Running data pipeline...')
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)

  write_fold_input_json(fold_input, output_dir)
  if model_runner is None:
    print('Skipping model inference...')
    output = fold_input
  elif exploration is not None and exploration.enabled:
    output = _run_exploration(
        fold_input, model_runner, output_dir, exploration, buckets=buckets,
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        **({'geometry_quality_options': geometry_quality_options}
           if geometry_quality_options is not None else {}))
  else:
    quality = None
    if geometry_quality_options is not None:
      quality = geometry_quality_outputs.ReportCollector(
          fold_input.name,
          pathlib.Path(output_dir) / f'{fold_input.sanitised_name()}_data.json',
          geometry_quality_options)
      quality.write(output_dir, status='partial')
    print(
        f'Predicting 3D structure for {fold_input.name} with'
        f' {len(fold_input.rng_seeds)} seed(s)...'
    )
    all_inference_results = predict_structure(
        fold_input=fold_input,
        model_runner=model_runner,
        buckets=buckets,
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        **({'geometry_quality_options': geometry_quality_options}
           if geometry_quality_options is not None else {}),
    )
    print(f'Writing outputs with {len(fold_input.rng_seeds)} seed(s)...')
    write_outputs(
        all_inference_results=all_inference_results,
        output_dir=output_dir,
        job_name=fold_input.sanitised_name(),
    )
    if quality is not None:
      _collect_geometry_quality_annotations(
          all_inference_results, quality, fold_input, output_dir,
          run_id='single', weight=model_runner._model_config.bias_weight,
          sigma=model_runner._model_config.bias_sigma)
      quality.write(output_dir, status='complete')
    output = all_inference_results

  print(f'Fold job {fold_input.name} done, output written to {output_dir}\n')
  return output


def _run_exploration(
    fold_input, model_runner, output_dir, options, *, buckets=None,
    ref_max_modified_date=None, conformer_max_iterations=None,
    geometry_quality_options=None,
):
  """One prepared target, isolated runs, compact CPU vectors, final clustering."""
  root = pathlib.Path(output_dir).resolve()
  samples = model_runner._model_config.heads.diffusion.eval.num_samples
  workload = options.workload(len(fold_input.rng_seeds), samples)
  print('Requested exploration workload: ' + json.dumps(workload, sort_keys=True))
  if bool(getattr(model_runner._model_config, 'return_cluster_features', False)) != options.cluster_models:
    raise ValueError('Runner configuration does not match requested clustering.')
  ccd = chemical_components.cached_ccd(user_ccd=fold_input.user_ccd)
  prepared = featurisation.featurise_input(
      fold_input=fold_input, buckets=buckets, ccd=ccd, verbose=True,
      ref_max_modified_date=ref_max_modified_date,
      conformer_max_iterations=conformer_max_iterations, max_msa=_MAX_MSA.value)
  if len(prepared) != len(fold_input.rng_seeds):
    raise ValueError('Prepared features must match requested seeds.')
  quality = None
  quality_kwargs = {}
  if geometry_quality_options is not None:
    quality = geometry_quality_outputs.ReportCollector(
        fold_input.name, root / f'{fold_input.sanitised_name()}_data.json',
        geometry_quality_options)
    quality.write(root, status='partial')
    quality_kwargs = dict(
        geometry_quality_options=geometry_quality_options,
        geometry_quality_context=_select_geometry_quality_context(
            prepared, fold_input, ccd, geometry_quality_options))
  collector = None
  if options.cluster_models:
    signature = None
    for example in prepared:
      current = clustering_features.layout_signature(example)
      context = clustering_features.make_context(
          example, fold_input, **options.feature_options)
      if signature is not None and signature != current:
        raise ValueError('Clustering atom layout changed between prepared seeds.')
      signature = current
    ligand_chain = str(prepared[0]['token_atoms_layout'].item().chain_id.flat[
        int(context['ligand_atom_indices'][0])])
    collector = pose_clustering.InMemoryClusters(
        options.cluster_k, target_name=fold_input.name,
        query_input_json=str(root / f'{fold_input.sanitised_name()}_data.json'),
        ligand_chain=ligand_chain, max_memory_bytes=options.max_memory_bytes,
        feature_provenance=dict(
            source='post_confidence_pairformer',
            pooling='ligand_single_and_bidirectional_pocket_weighted_pairs',
            normalization='three_equal_unit_norm_blocks',
            pocket_radius_A=options.radius, pocket_falloff_A=options.falloff,
            atom_layout_sha256=signature, model_parameters='shared_within_target',
            interpretation='exploratory_representation_not_validated_pose_states'))
  manifest = dict(
      schema_version=1, target_name=fold_input.name,
      options=options.as_dict(), workload=workload, runs=[],
      clustering_status='pending' if collector is not None else 'disabled')
  if quality is not None:
    manifest.update(geometry_quality_status='pending',
                    geometry_quality_options=geometry_quality_options.as_dict())

  def save_manifest():
    (root / 'exploration_manifest.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + '\n')

  def collect_results(results, point, folder, annotations):
    # Keep all ResultsForSeed, inference and array views in a short-lived scope.
    # Only collector-owned vector copies and scalar metadata may cross runs.
    for result in results:
      if result.pose_cluster_layout != signature or result.pose_cluster_ligand_chain != ligand_chain:
        raise ValueError('Clustering selection/layout changed between sweep combinations.')
      values = result.pose_cluster_features
      if values is None:
        raise RuntimeError('Requested pose features are missing; no coordinate fallback.')
      for sample, inference in enumerate(result.inference_results):
        valid = bool(values['pose_cluster_valid'][sample])
        code = int(values['pose_cluster_reason'][sample])
        reason = None if valid else (
            clustering_features.reason_name(code) if code else 'invalid_feature')
        model_id = f'{point.run_id}:seed-{result.seed}:sample-{sample}'
        name = f'{fold_input.sanitised_name()}_seed-{result.seed}_sample-{sample}'
        structure = folder / f'seed-{result.seed}_sample-{sample}' / f'{name}_model.cif'
        if not structure.is_file():
          raise FileNotFoundError(f'Ordinary structure output is missing: {structure}')
        ranking = float(inference.metadata.get('ranking_score', float('nan')))
        collector.add(
            model_id, values['pose_cluster_features'][sample], valid=valid, reason=reason,
            run_id=point.run_id, bias_weight=point.weight, bias_sigma=point.sigma,
            seed=int(result.seed), sample=sample, structure_path=str(structure),
            ranking_score=ranking if np.isfinite(ranking) else None,
            **(annotations[model_id] if quality is not None else {}))

  save_manifest()
  for point_index, point in enumerate(options.points):
    folder = root / point.run_id if options.is_sweep else root
    folder.mkdir(parents=True, exist_ok=True)
    run = dict(run_id=point.run_id, bias_weight=point.weight,
               bias_sigma=point.sigma, output_dir=str(folder.relative_to(root)),
               status='running')
    manifest['runs'].append(run)
    save_manifest()
    stage = 'prediction'
    try:
      runner = model_runner.with_bias(point.weight, point.sigma) if options.is_sweep else model_runner
      if options.is_sweep:
        write_fold_input_json(fold_input, folder)
      results = predict_structure(
          fold_input, runner, buckets=buckets,
          ref_max_modified_date=ref_max_modified_date,
          conformer_max_iterations=conformer_max_iterations,
          pose_cluster_options=options.feature_options,
          featurised_examples=prepared,
          **quality_kwargs)
      write_outputs(results, folder, fold_input.sanitised_name())
      run['prediction_status'] = 'complete'
      run['model_count'] = sum(len(item.inference_results) for item in results)
      annotations = {}
      if quality is not None:
        stage = 'geometry_quality'
        annotations = _collect_geometry_quality_annotations(
            results, quality, fold_input, folder, run_id=point.run_id,
            weight=point.weight, sigma=point.sigma)
        quality.write(root, status='partial')
        # Even a final-point feature collection failure must not discard a
        # completed target's independent geometry annotations.
        if point_index == len(options.points) - 1:
          quality.write(root, status='complete')
          manifest['geometry_quality_status'] = 'complete'
        else:
          manifest['geometry_quality_status'] = 'partial'
        run['geometry_quality_status'] = 'complete'
      if collector is not None:
        stage = 'features'
        collect_results(results, point, folder, annotations)
        run['feature_status'] = 'complete'
      run['status'] = 'complete'
      save_manifest()
      # Only pooled vectors/metadata survive across parameter combinations.
      del results, runner, annotations
    except Exception as exc:
      run.update(status='failed', error=str(exc))
      if stage == 'geometry_quality':
        run['geometry_quality_status'] = 'failed'
        manifest.update(geometry_quality_status='failed',
                        geometry_quality_error=str(exc))
        if collector is not None:
          manifest.update(clustering_status='blocked',
                          clustering_blocked_by='geometry_quality')
      elif collector is not None:
        manifest.update(clustering_status='failed', clustering_error=str(exc))
        if run.get('prediction_status') == 'complete':
          run['feature_status'] = 'failed'
      save_manifest()
      raise
  if collector is not None:
    try:
      written = collector.write(root)
      manifest['clustering_status'] = 'complete'
      manifest['cluster_summary'] = written['report']['summary']
      print('Pose cluster summary: ' + json.dumps(manifest['cluster_summary'], sort_keys=True))
    except (ValueError, MemoryError) as exc:
      manifest.update(clustering_status='failed', clustering_error=str(exc))
      save_manifest()
      raise ValueError(f'Clustering failed; ordinary model outputs retained: {exc}') from exc
  save_manifest()
  return manifest


def main(_):
  # Reject this invalid pair before GPU/model setup, pipeline work or outputs,
  # including pipeline-only invocations. Keep the direct-inference guard too.
  if (
      _REPULSION_ALLOW_TEMPLATE_SEQUENCE_MISMATCH.value
      and not _REPULSION_FROM_TEMPLATES.value
  ):
    raise ValueError(
        '--repulsion_allow_template_sequence_mismatch requires'
        ' --repulsion_from_templates=true.'
    )
  metric = _validate_repulsion_options()
  exploration = _validate_exploration_options(metric)
  geometry_options = _validate_geometry_quality_options()
  if _JAX_COMPILATION_CACHE_DIR.value is not None:
    jax.config.update(
        'jax_compilation_cache_dir', _JAX_COMPILATION_CACHE_DIR.value
    )

  if _JSON_PATH.value is None == _INPUT_DIR.value is None:
    raise ValueError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )

  if not _RUN_INFERENCE.value and not _RUN_DATA_PIPELINE.value:
    raise ValueError(
        'At least one of --run_inference or --run_data_pipeline must be'
        ' set to true.'
    )

  if _INPUT_DIR.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_dir(
        pathlib.Path(_INPUT_DIR.value)
    )
  elif _JSON_PATH.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_path(
        pathlib.Path(_JSON_PATH.value)
    )
  else:
    raise AssertionError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )

  # Make sure we can create the output directory before running anything.
  try:
    os.makedirs(_OUTPUT_DIR.value, exist_ok=True)
  except OSError as e:
    print(f'Failed to create output directory {_OUTPUT_DIR.value}: {e}')
    raise

  if _RUN_INFERENCE.value:
    # Fail early on incompatible devices, but only if we're running inference.
    try:
      gpu_devices = jax.local_devices(backend='gpu')
    except RuntimeError as exc:
      raise RuntimeError(
          'CUDA initialization failed. Check the host NVIDIA driver, '
          'NVIDIA Container Toolkit, docker run --gpus all, and the '
          'Blackwell setup guide in docs/blackwell.md.'
      ) from exc
    selected_gpu = gpu_compatibility.select_gpu(gpu_devices, _GPU_DEVICE.value)
    if gpu_devices:
      compute_capability = gpu_compatibility.compute_capability(
          selected_gpu.compute_capability
      )
      print(
          f'GPU: {selected_gpu.device_kind}; CUDA compute capability '
          f'{compute_capability[0]}.{compute_capability[1]}; JAX {jax.__version__}'
      )
      if compute_capability < (6, 0):
        raise ValueError(
            'AlphaFold 3 requires at least GPU compute capability 6.0 (see'
            ' https://developer.nvidia.com/cuda-gpus).'
        )
      elif (7, 0) <= compute_capability < (8, 0):
        xla_flags = os.environ.get('XLA_FLAGS')
        required_flag = '--xla_disable_hlo_passes=custom-kernel-fusion-rewriter'
        if not xla_flags or required_flag not in xla_flags:
          raise ValueError(
              'For devices with GPU compute capability 7.x (see'
              ' https://developer.nvidia.com/cuda-gpus) the ENV XLA_FLAGS must'
              f' include "{required_flag}".'
          )
        if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
          raise ValueError(
              'For devices with GPU compute capability 7.x (see'
              ' https://developer.nvidia.com/cuda-gpus) the'
              ' --flash_attention_implementation must be set to "xla".'
          )

  notice = textwrap.wrap(
      'Running AlphaFold 3. Please note that standard AlphaFold 3 model'
      ' parameters are only available under terms of use provided at'
      ' https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md.'
      ' If you do not agree to these terms and are using AlphaFold 3 derived'
      ' model parameters, cancel execution of AlphaFold 3 inference with'
      ' CTRL-C, and do not use the model parameters.',
      break_long_words=False,
      break_on_hyphens=False,
      width=80,
  )
  print('\n' + '\n'.join(notice) + '\n')

  max_template_date = datetime.date.fromisoformat(_MAX_TEMPLATE_DATE.value)
  if _RUN_DATA_PIPELINE.value:
    expand_path = lambda x: replace_db_dir(x, DB_DIR.value)
    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=_JACKHMMER_BINARY_PATH.value,
        nhmmer_binary_path=_NHMMER_BINARY_PATH.value,
        hmmalign_binary_path=_HMMALIGN_BINARY_PATH.value,
        hmmsearch_binary_path=_HMMSEARCH_BINARY_PATH.value,
        hmmbuild_binary_path=_HMMBUILD_BINARY_PATH.value,
        small_bfd_database_path=expand_path(_SMALL_BFD_DATABASE_PATH.value),
        mgnify_database_path=expand_path(_MGNIFY_DATABASE_PATH.value),
        uniprot_cluster_annot_database_path=expand_path(
            _UNIPROT_CLUSTER_ANNOT_DATABASE_PATH.value
        ),
        uniref90_database_path=expand_path(_UNIREF90_DATABASE_PATH.value),
        ntrna_database_path=expand_path(_NTRNA_DATABASE_PATH.value),
        rfam_database_path=expand_path(_RFAM_DATABASE_PATH.value),
        rna_central_database_path=expand_path(_RNA_CENTRAL_DATABASE_PATH.value),
        pdb_database_path=expand_path(_PDB_DATABASE_PATH.value),
        seqres_database_path=expand_path(_SEQRES_DATABASE_PATH.value),
        jackhmmer_n_cpu=_JACKHMMER_N_CPU.value,
        nhmmer_n_cpu=_NHMMER_N_CPU.value,
        max_template_date=max_template_date,
    )
  else:
    data_pipeline_config = None

  if _RUN_INFERENCE.value:
    devices = jax.local_devices(backend='gpu')
    print(
        f'Found local devices: {devices}, using device {_GPU_DEVICE.value}:'
        f' {devices[_GPU_DEVICE.value]}'
    )

    print('Building model from scratch...')
    model_runner = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=typing.cast(
                attention.Implementation, _FLASH_ATTENTION_IMPLEMENTATION.value
            ),
            num_diffusion_samples=_NUM_DIFFUSION_SAMPLES.value,
            n_smooth=_N_SMOOTH.value,
            bias_sigma=_BIAS_SIGMA.value,
            bias_weight=_BIAS_WEIGHT.value,
            bias_tmin=_BIAS_TMIN.value,
            bias_restrict=_BIAS_RESTRICT.value,
            cut_rmsd=_CUT_RMSD.value,
            num_recycles=_NUM_RECYCLES.value,
            return_embeddings=_SAVE_EMBEDDINGS.value,
            return_cluster_features=exploration.cluster_models,
            repulsion_metric=metric,
            repulsion_lddt_softness=_REPULSION_LDDT_SOFTNESS.value,
            pocket_bias_enabled=_POCKET_BIAS.value,
            pocket_source=_POCKET_SOURCE.value,
            pocket_radius=_POCKET_RADIUS.value,
            pocket_falloff=_POCKET_FALLOFF.value,
            bias_mode=_BIAS_MODE.value,
            **(dict(
                attraction_potential=_ATTRACTION_POTENTIAL.value,
                attraction_huber_delta=_ATTRACTION_HUBER_DELTA.value,
            ) if _ATTRACTION_POTENTIAL.value != 'gaussian' else {}),
        ),
        device=devices[_GPU_DEVICE.value],
        model_dir=pathlib.Path(MODEL_DIR.value),
    )
    # Check we can load the model parameters before launching anything.
    print('Checking that model parameters can be loaded...')
    _ = model_runner.model_params
  else:
    model_runner = None

  num_fold_inputs = 0
  for fold_input in fold_inputs:
    if _NUM_SEEDS.value is not None:
      print(f'Expanding fold job {fold_input.name} to {_NUM_SEEDS.value} seeds')
      fold_input = fold_input.with_multiple_seeds(_NUM_SEEDS.value)
    process_fold_input(
        fold_input=fold_input,
        data_pipeline_config=data_pipeline_config,
        model_runner=model_runner,
        output_dir=os.path.join(_OUTPUT_DIR.value, fold_input.sanitised_name()),
        buckets=tuple(int(bucket) for bucket in _BUCKETS.value),
        ref_max_modified_date=max_template_date,
        conformer_max_iterations=_CONFORMER_MAX_ITERATIONS.value,
        force_output_dir=_FORCE_OUTPUT_DIR.value,
        **({'exploration': exploration} if exploration.enabled else {}),
        **({'geometry_quality_options': geometry_options}
           if geometry_options is not None else {}),
    )
    num_fold_inputs += 1

  print(f'Done running {num_fold_inputs} fold jobs.')


if __name__ == '__main__':
  flags.mark_flags_as_required(['output_dir'])
  app.run(main)
