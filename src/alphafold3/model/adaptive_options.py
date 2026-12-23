"""Host-only configuration for opt-in adaptive completed-seed history."""

from __future__ import annotations

import dataclasses
import math
import numbers
import struct


@dataclasses.dataclass(frozen=True)
class Options:
  """Uncalibrated engineering defaults, not biological efficacy settings."""

  warmup: int = 10
  capacity: int = 100
  refresh_seeds: int = 1
  neighbors: int = 5
  radius_floor: float = .5
  near_ratio: float = .5
  far_ratio: float = 2.
  pair_batch_size: int = 8

  def __post_init__(self):
    for name in ('warmup', 'capacity', 'refresh_seeds', 'neighbors',
                 'pair_batch_size'):
      value = getattr(self, name)
      if (isinstance(value, bool) or not isinstance(value, numbers.Integral)
          or value <= 0):
        raise ValueError(f'{name} must be a positive integer.')
      object.__setattr__(self, name, int(value))
    if not self.capacity >= self.warmup >= self.neighbors + 1:
      raise ValueError('Require capacity >= warmup >= neighbors + 1.')
    for name in ('radius_floor', 'near_ratio', 'far_ratio'):
      value = _finite_scalar(getattr(self, name), name, minimum=0., strict=True)
      object.__setattr__(self, name, value)
    if _float32(self.near_ratio) >= _float32(self.far_ratio):
      raise ValueError('Require near_ratio < far_ratio in runtime float32.')


def _float32(value):
  return struct.unpack('f', struct.pack('f', value))[0]


def _finite_scalar(value, name, *, minimum, strict=False):
  if (isinstance(value, bool) or not isinstance(value, numbers.Real)
      or not math.isfinite(value)
      or (value <= minimum if strict else value < minimum)):
    relation = '>' if strict else '>='
    raise ValueError(f'{name} must be a finite scalar {relation} {minimum}.')
  try:
    runtime = _float32(value)
  except (OverflowError, struct.error):
    runtime = math.inf
  if not math.isfinite(runtime) or (value > 0 and runtime <= 0):
    raise ValueError(
        f'{name} must remain finite and, if positive, nonzero in runtime float32.')
  return float(value)


def options_from_flags(options) -> Options:
  """Read an actual Abseil FlagHolder mapping into validated options."""
  return Options(**{
      field.name: options[f'adaptive_history_{field.name}'].value
      for field in dataclasses.fields(Options)})


def validate_flags(options) -> bool:
  """Validate parsed Abseil holders, including explicitly supplied defaults.

  Pocket guidance is deliberately permitted: only external/template *force*
  references are incompatible. Ordinary template conditioning is unaffected.
  """
  enabled = options['adaptive_history'].value
  tuning = [f'adaptive_history_{field.name}'
            for field in dataclasses.fields(Options)]
  if not enabled:
    for name in tuning:
      if options[name].present:
        raise ValueError(f'--{name} requires --adaptive_history=true.')
    return False
  options_from_flags(options)
  if options['repulsion_metric'].value not in ('bisymrmsd', 'biSymRMSD'):
    raise ValueError('--adaptive_history requires --repulsion_metric=bisymrmsd.')
  if not options['bias_history'].value:
    raise ValueError('--adaptive_history requires --bias_history=true.')
  if options['bias_mode'].present:
    raise ValueError('Explicit --bias_mode cannot be combined with adaptive history.')
  for name in ('repulsion_references', 'attract_references', 'repel_references'):
    if options[name].value is not None:
      raise ValueError(f'--{name} cannot be combined with adaptive history.')
  if options['repulsion_from_templates'].value:
    raise ValueError(
        '--repulsion_from_templates cannot be combined with adaptive history.')
  for name, minimum in (('bias_weight', 0.), ('bias_sigma', .1), ('bias_tmin', 0.)):
    _finite_scalar(options[name].value, f'--{name}', minimum=minimum)
  return True
