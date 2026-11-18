#!/usr/bin/env python3
"""Average power of the local node from energy counters read before and after a run.

Sources (one per run, both read the same telemetry hardware):
    nvml  NVIDIA GPU and module energy (default). cpu<i> = module - GPU,
          i.e. Grace, LPDDR and SysIO on a Grace Hopper superchip.
    cray  HPE Cray /sys/cray/pm_counters: accel<i>, cpu<i> and node energy,
          with the counters' own timestamps.

Nothing is sampled during the run. Only the local node is measured; in a
multi-node run that is the node the benchmark is launched from.
A missing source gives no columns; a counter that fails or resets gives None.
"""
from __future__ import annotations

import logging
import os
import time

log = logging.getLogger(__name__)

try:
    import pynvml
except ImportError:
    pynvml = None

SOURCES = ('nvml', 'cray')

_PM = '/sys/cray/pm_counters'


class Power:
    def __init__(self, source: str):
        if source not in SOURCES:
            raise ValueError(f"power source must be one of {SOURCES} or None, not {source!r}")
        self.source = source
        self._start = {}

    def start(self) -> None:
        self._start = self._read()

    def stop(self) -> dict[str, float | None]:
        """Average power per counter since start(), as {'gpu0 (W)': ..., 'cpu0 (W)': ...}."""
        end = self._read()
        if self.source == 'cray':
            return self._cray_avg(self._start, end)
        return self._nvml_avg(self._start, end)

    def _read(self) -> dict:
        if self.source == 'cray':
            return _read_cray()
        return _read_nvml()

    @staticmethod
    def _cray_avg(a: dict, b: dict) -> dict:
        out = {}
        reset = a.get('generation') != b.get('generation')
        for name in a:
            if name == 'generation' or name not in b:
                continue
            (j0, t0), (j1, t1) = a[name], b[name]
            if reset or t1 <= t0:
                out[f'{name} (W)'] = None
            else:
                out[f'{name} (W)'] = (j1 - j0) / (t1 - t0)
        return out

    @staticmethod
    def _nvml_avg(a: dict, b: dict) -> dict:
        out = {}
        if not a or not b:
            return out
        dt = b['time'] - a['time']
        for i in sorted(k for k in a if k != 'time'):
            gpu0, mod0 = a[i]
            gpu1, mod1 = b[i]
            gpu = (gpu1 - gpu0) / dt if gpu0 is not None and gpu1 is not None else None
            mod = (mod1 - mod0) / dt if mod0 is not None and mod1 is not None else None
            out[f'gpu{i} (W)'] = gpu
            out[f'cpu{i} (W)'] = mod - gpu if mod is not None and gpu is not None else None
        return out


def _read_cray() -> dict:
    """{'gpu0': (J, s), 'cpu0': (J, s), ..., 'node': (J, s), 'generation': str}, {} without pm_counters."""
    if not os.path.isdir(_PM):
        return {}
    data = {}
    for i in range(16):
        for name, file in ((f'gpu{i}', f'accel{i}_energy'), (f'cpu{i}', f'cpu{i}_energy')):
            value = _read_pm(file)
            if value is not None:
                data[name] = value
    value = _read_pm('energy')
    if value is not None:
        data['node'] = value
    with open(os.path.join(_PM, 'generation')) as f:
        data['generation'] = f.read().strip()
    return data


def _read_pm(file: str) -> tuple[float, float] | None:
    # "<joules> J <microseconds> us"
    path = os.path.join(_PM, file)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        words = f.read().split()
    return float(words[0]), float(words[2]) / 1e6


def _read_nvml() -> dict:
    """{'time': s, i: (gpu J, module J)} for every GPU on the node, {} without NVML."""
    if pynvml is None:
        return {}
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return {}
    data = {'time': time.time()}
    try:
        fields = [
            (pynvml.NVML_FI_DEV_ENERGY, pynvml.NVML_POWER_SCOPE_GPU),
            (pynvml.NVML_FI_DEV_ENERGY, pynvml.NVML_POWER_SCOPE_MODULE),
        ]
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            values = []
            for r in pynvml.nvmlDeviceGetFieldValues(h, fields):
                # energy in mJ
                values.append(r.value.ullVal / 1000 if r.nvmlReturn == 0 else None)
            data[i] = tuple(values)
    except pynvml.NVMLError as e:
        log.info(f"NVML energy read failed: {e}")
    finally:
        pynvml.nvmlShutdown()
    if len(data) == 1:
        return {}
    return data
