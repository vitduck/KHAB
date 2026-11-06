#!/usr/bin/env python3

import os
import logging

from dataclasses import dataclass, field
from typing import Optional
from device import Device

log = logging.getLogger(__name__)

# optional: without pynvml there is no GPU detection
try:
    import pynvml
except ImportError:
    pynvml = None


@dataclass
class GPU(Device):
    vendor: str = 'Unknown'
    count: int = 0
    devices: list[dict] = field(default_factory=list)

    @property
    def name(self) -> str:
        raw = self.devices[0]['name'] if self.devices else ''
        return raw.replace(' ', '_')

    def __post_init__(self):
        if pynvml is None:
            log.info("pynvml not installed, no GPU detection")
            return

        # no driver is a normal CPU-only host, not a failure
        try:
            pynvml.nvmlInit()
        except (pynvml.NVMLError_LibraryNotFound, pynvml.NVMLError_DriverNotLoaded):
            log.info("No NVIDIA driver, no GPU detection")
            return

        try:
            visible = self._visible(pynvml.nvmlDeviceGetCount())

            # index is the CUDA device number, as the application sees it
            for i, h in enumerate(visible):
                raw_name = pynvml.nvmlDeviceGetName(h)
                raw_uuid = pynvml.nvmlDeviceGetUUID(h)

                self.devices.append({
                    'index': i,
                    'name': raw_name.decode() if isinstance(raw_name, bytes) else raw_name,
                    'uuid': raw_uuid.decode() if isinstance(raw_uuid, bytes) else raw_uuid,
                    'memory': pynvml.nvmlDeviceGetMemoryInfo(h).total,
                    'affinity': self._numa(h),
                })

            self.count = len(self.devices)
            if self.count > 0:
                self.vendor = 'nvidia'
        except Exception as e:
            log.warning("GPU detection failed: %s", e)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def _visible(self, total: int) -> list:
        """Return NVML handles of the GPUs in CUDA_VISIBLE_DEVICES (index or UUID), in that order."""
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(total)]

        env = os.environ.get('CUDA_VISIBLE_DEVICES')
        if env is None:
            return handles

        uuids = []
        for h in handles:
            raw_uuid = pynvml.nvmlDeviceGetUUID(h)
            uuids.append(raw_uuid.decode() if isinstance(raw_uuid, bytes) else raw_uuid)

        # CUDA stops at the first entry it cannot resolve
        visible = []
        for entry in env.split(','):
            entry = entry.strip()
            if entry.isdigit():
                i = int(entry)
                if i >= total:
                    break
                visible.append(handles[i])
            else:
                matches = [i for i, u in enumerate(uuids) if entry and u.startswith(entry)]
                if len(matches) != 1:
                    break
                visible.append(handles[matches[0]])
        return visible

    def _numa(self, handle) -> Optional[int]:
        """Return the NUMA node of the CPU closest to the GPU (lowest set bit of the NVML node mask)."""
        try:
            mask = pynvml.nvmlDeviceGetMemoryAffinity(handle, 4, pynvml.NVML_AFFINITY_SCOPE_NODE)
            for word, bits in enumerate(mask):
                for bit in range(64):
                    if bits >> bit & 1:
                        return word * 64 + bit
        except Exception as e:
            log.warning("NUMA detection failed: %s", e)
        return None

    def memory(self, gpu_id: int = 0) -> Optional[int]:
        return self.devices[gpu_id]['memory'] if 0 <= gpu_id < self.count else None

    def affinity(self, gpu_ids: Optional[list[int]] = None) -> list:
        targets = range(self.count) if gpu_ids is None else gpu_ids
        return [
            self.devices[i]['affinity'] if 0 <= i < self.count else None
            for i in targets
        ]

    def info(self) -> None:
        for d in self.devices:
            log.info(
                "GPU %d: %s / UUID: %s / VRAM: %d GB / Affinity: %s",
                d['index'], d['name'], d['uuid'],
                int(d['memory'] / 1024**3), d['affinity'],
            )
