# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Small GPU validation helpers already imported by the supplied driver."""

import numbers
import re


def select_gpu(devices, index):
  if not devices:
    raise ValueError('No GPU devices are available.')
  if isinstance(index, bool) or not isinstance(index, numbers.Integral):
    raise ValueError('--gpu_device must be an integer device index.')
  if not 0 <= index < len(devices):
    raise ValueError(
        f'--gpu_device={index} is out of range for {len(devices)} GPU device(s).'
    )
  return devices[index]


def compute_capability(value):
  """Normalize JAX tuple, dotted string, or integer SM versions."""
  if isinstance(value, (tuple, list)) and len(value) == 2:
    if all(
        isinstance(part, numbers.Integral)
        and not isinstance(part, bool) and part >= 0
        for part in value
    ):
      return int(value[0]), int(value[1])
  elif isinstance(value, numbers.Integral) and not isinstance(value, bool):
    if value >= 10:
      return divmod(int(value), 10)
  elif isinstance(value, str):
    match = re.fullmatch(r'(?:sm_)?(\d+)\.(\d+)', value)
    if match:
      return tuple(map(int, match.groups()))
    match = re.fullmatch(r'(?:sm_)?(\d{2,})', value)
    if match:
      return divmod(int(match.group(1)), 10)
  raise ValueError(f'Unsupported GPU compute capability {value!r}.')
