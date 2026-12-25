"""Pure host-side declarations for optional bias sweeps and pose clustering.

No model, feature, native, or array libraries are imported here.  Drivers should
call :func:`parse_options` before setup, then ``options.workload(...)`` once the
requested seed and sample counts are known.  Nothing in this module starts
inference, changes ordinary bias controls, exports embeddings, or chooses a grid
implicitly.
"""

from dataclasses import dataclass
import itertools
import math
from numbers import Integral, Real
import re


_MIB = 1024 * 1024
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')


@dataclass(frozen=True)
class SweepPoint:
  """One inference combination; IDs never encode rounded parameter values."""

  run_id: str
  weight: float
  sigma: float


@dataclass(frozen=True)
class Options:
  """Validated, immutable exploration declarations returned by parse_options.

  Sweep axes are sorted tuples, or ``None`` when not explicitly requested.
  ``points`` always includes the ordinary ``single`` point when unswept.
  ``base_weight`` and ``base_sigma`` retain ordinary controls even when an axis
  overrides them.  Memory is expressed in bytes (CLI MB means binary MiB).
  """

  cluster_models: bool
  cluster_k: int | None
  ligand_chain: str | None
  radius: float
  falloff: float
  max_memory_bytes: int
  base_weight: float
  base_sigma: float
  metric: str
  dual_enabled: bool
  save_embeddings: bool
  run_inference: bool
  sweep_bias_weights: tuple[float, ...] | None
  sweep_bias_sigmas: tuple[float, ...] | None
  points: tuple[SweepPoint, ...]

  @property
  def is_sweep(self) -> bool:
    """Whether at least one axis was explicitly supplied, even if singleton."""
    return (self.sweep_bias_weights is not None
            or self.sweep_bias_sigmas is not None)

  @property
  def enabled(self) -> bool:
    """Whether the parent must take the exploration inference path."""
    return self.cluster_models or self.is_sweep

  @property
  def feature_options(self) -> dict | None:
    """Arguments for compact clustering features, never embedding export."""
    if not self.cluster_models:
      return None
    return dict(
        ligand_chain=self.ligand_chain, radius=self.radius, falloff=self.falloff)

  def workload(self, num_seeds: int, num_samples: int) -> dict:
    """Describe requested work, checking K against all requested models.

    K is bounded by the *requested* total, not the eventual valid/distinct
    feature count, which cannot be known before inference.
    """
    seeds = _positive_integer(num_seeds, 'num_seeds')
    samples = _positive_integer(num_samples, 'num_samples')
    combinations = len(self.points)
    total = combinations * seeds * samples
    if self.cluster_k is not None and self.cluster_k > total:
      raise ValueError(
          f'cluster_k ({self.cluster_k}) exceeds requested models_total ({total}).')
    return dict(
        sweep_enabled=self.is_sweep,
        combinations=combinations,
        seeds_per_combination=seeds,
        samples_per_seed=samples,
        models_total=total,
        cluster_models=self.cluster_models,
        cluster_k=self.cluster_k)

  def as_dict(self) -> dict:
    """Return fresh JSON-safe declarations and exact float-valued points.

    Unset axes remain null, distinct from explicitly supplied singleton axes.
    Python/JSON round-trip float representations retain full precision; run IDs
    depend only on the sorted grid index, never on formatted float values.
    This is configuration provenance, not an inference or embedding payload.
    """
    return dict(
        cluster_models=self.cluster_models,
        cluster_k=self.cluster_k,
        ligand_chain=self.ligand_chain,
        radius=self.radius,
        falloff=self.falloff,
        max_memory_bytes=self.max_memory_bytes,
        base_weight=self.base_weight,
        base_sigma=self.base_sigma,
        metric=self.metric,
        dual_enabled=self.dual_enabled,
        save_embeddings=self.save_embeddings,
        run_inference=self.run_inference,
        sweep_bias_weights=(None if self.sweep_bias_weights is None
                            else list(self.sweep_bias_weights)),
        sweep_bias_sigmas=(None if self.sweep_bias_sigmas is None
                           else list(self.sweep_bias_sigmas)),
        is_sweep=self.is_sweep,
        enabled=self.enabled,
        points=[dict(run_id=p.run_id, weight=p.weight, sigma=p.sigma)
                for p in self.points])


def _positive_integer(value, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
    raise ValueError(f'{name} must be a positive integer (not bool).')
  return int(value)


def _finite_number(value, name: str, minimum: float, *, positive=False) -> float:
  if isinstance(value, bool) or not isinstance(value, Real):
    raise ValueError(f'{name} must be a finite number (not bool).')
  try:
    number = float(value)
  except (ValueError, OverflowError) as exc:
    raise ValueError(f'{name} must be a finite number.') from exc
  if (not math.isfinite(number) or number < minimum
      or (positive and number == 0.)):
    bound = 'strictly positive' if positive else f'>= {minimum}'
    raise ValueError(f'{name} must be finite and {bound}.')
  # Give equivalent spellings of zero the same canonical provenance.
  return number if number else 0.


def _axis(value, name: str, minimum: float) -> tuple[float, ...] | None:
  if value is None:
    return None
  if isinstance(value, str):
    entries = value.split(',')
  elif isinstance(value, (list, tuple)):
    entries = value
  else:
    raise ValueError(f'{name} must be a comma string or a list/tuple of strings.')
  if not entries:
    raise ValueError(f'{name} must contain at least one value.')
  values = []
  seen = set()
  for entry in entries:
    # Permit padding around a number, but not blank entries, embedded
    # whitespace, Python underscores, nested CSV entries, or nondecimal syntax.
    if not isinstance(entry, str) or not _NUMBER.fullmatch(entry.strip()):
      raise ValueError(f'{name} contains an empty or malformed number: {entry!r}.')
    number = _finite_number(float(entry.strip()), name, minimum)
    if number in seen:
      raise ValueError(f'{name} contains duplicate numeric value {number!r}.')
    seen.add(number)
    values.append(number)
  return tuple(sorted(values))


def parse_options(
    *,
    cluster_models=False,
    cluster_k=None,
    sweep_bias_weights=None,
    sweep_bias_sigmas=None,
    cluster_ligand_chain=None,
    cluster_pocket_radius=6.,
    cluster_pocket_falloff=4.,
    cluster_memory_mb=256,
    base_weight=100.,
    base_sigma=2.,
    metric='ca_rmsd',
    dual_enabled=False,
    save_embeddings=False,
    run_inference=True,
) -> Options:
  """Validate CLI values without importing AF3 or changing ordinary controls.

  List flags accept a decimal comma string or list/tuple of decimal strings;
  surrounding whitespace is ignored, but empty/malformed entries are errors.
  An unset axis uses its ordinary base value.  Explicit axes are numerically
  sorted and combined weight-major, sigma-minor.  IDs are ``sweep-0000``, etc.,
  or ``single`` without a sweep.  No extra zero-bias run is added.

  Numeric CLI controls must be real numbers, K and memory MiB positive
  integers, and switches actual bools.  Radius/falloff must be positive; weights
  may be zero and sigma has the ordinary bias flag's minimum of 0.1 Angstrom.
  Invalid configurations raise ValueError before any model setup.
  """
  for name, value in (
      ('cluster_models', cluster_models), ('dual_enabled', dual_enabled),
      ('save_embeddings', save_embeddings), ('run_inference', run_inference)):
    if not isinstance(value, bool):
      raise ValueError(f'{name} must be bool.')

  if cluster_k is not None:
    cluster_k = _positive_integer(cluster_k, 'cluster_k')
  if cluster_models and cluster_k is None:
    raise ValueError('cluster_models requires cluster_k.')
  if not cluster_models and cluster_k is not None:
    raise ValueError('cluster_k requires cluster_models.')

  if cluster_ligand_chain is not None and (
      not isinstance(cluster_ligand_chain, str)
      or not cluster_ligand_chain
      or any(c.isspace() for c in cluster_ligand_chain)):
    raise ValueError('cluster_ligand_chain must be a nonempty chain ID without whitespace.')
  radius = _finite_number(
      cluster_pocket_radius, 'cluster_pocket_radius', 0., positive=True)
  falloff = _finite_number(
      cluster_pocket_falloff, 'cluster_pocket_falloff', 0., positive=True)
  memory_mb = _positive_integer(cluster_memory_mb, 'cluster_memory_mb')
  if not cluster_models and (
      cluster_ligand_chain is not None or radius != 6. or falloff != 4.
      or memory_mb != 256):
    raise ValueError('Nondefault clustering options require cluster_models.')

  if metric == 'biSymRMSD':
    metric = 'bisymrmsd'
  if not isinstance(metric, str) or metric not in (
      'ca_rmsd', 'bisymrmsd', 'lddt_pli'):
    raise ValueError(f'Unknown metric: {metric!r}.')
  base_weight = _finite_number(base_weight, 'base_weight', 0.)
  base_sigma = _finite_number(base_sigma, 'base_sigma', .1)
  weights = _axis(sweep_bias_weights, 'sweep_bias_weights', 0.)
  sigmas = _axis(sweep_bias_sigmas, 'sweep_bias_sigmas', .1)
  is_sweep = weights is not None or sigmas is not None
  if is_sweep and dual_enabled:
    raise ValueError('Bias sweeps cannot be combined with dual_enabled guidance.')
  if sigmas is not None and metric == 'lddt_pli':
    raise ValueError('sweep_bias_sigmas is unused by metric lddt_pli.')
  if cluster_models and save_embeddings:
    raise ValueError('cluster_models cannot be combined with save_embeddings.')
  if (cluster_models or is_sweep) and not run_inference:
    raise ValueError('Exploration requires run_inference; pipeline-only mode is unsupported.')

  if is_sweep:
    points = tuple(
        SweepPoint(f'sweep-{i:04d}', weight, sigma)
        for i, (weight, sigma) in enumerate(itertools.product(
            weights if weights is not None else (base_weight,),
            sigmas if sigmas is not None else (base_sigma,))))
  else:
    points = (SweepPoint('single', base_weight, base_sigma),)
  return Options(
      cluster_models=cluster_models,
      cluster_k=cluster_k,
      ligand_chain=cluster_ligand_chain,
      radius=radius,
      falloff=falloff,
      max_memory_bytes=memory_mb * _MIB,
      base_weight=base_weight,
      base_sigma=base_sigma,
      metric=metric,
      dual_enabled=dual_enabled,
      save_embeddings=save_embeddings,
      run_inference=run_inference,
      sweep_bias_weights=weights,
      sweep_bias_sigmas=sigmas,
      points=points)
