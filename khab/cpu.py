#!/usr/bin/env python3

import os
import glob
import logging
import subprocess
import cpuinfo

from dataclasses import dataclass
from device import Device

log = logging.getLogger(__name__)

@dataclass
class CPU(Device):
    name: str = 'Unknown'
    vendor: str = 'Unknown'
    cores: int = 0
    threads: int = 0
    sockets: int = 0
    numa: int = 0
    memory: int = 0

    def __post_init__(self):
        try:
            info = cpuinfo.get_cpu_info()

            self.name = info.get('brand_raw', self.name)
            self.vendor = info.get('vendor_id_raw', self.vendor)
        except Exception as e:
            log.warning("CPU info detection failed: %s", e)

        # CPUs this process may run on (Slurm cgroup, taskset), not the whole node
        self.threads = len(os.sched_getaffinity(0))

        try:
            topo = self._topology()
            self.sockets = topo['sockets']
            self.numa = topo['numa']
            self.cores = self.threads // topo['smt']
        except Exception as e:
            log.warning("CPU topology detection failed: %s", e)

        # memory in bytes of the NUMA nodes with CPUs (GH200 HBM nodes have none)
        try:
            self.memory = self._meminfo()
        except Exception as e:
            log.warning("CPU memory detection failed: %s", e)

    def cpulist(self, node: int) -> str:
        """Return the CPUs of one NUMA node as the kernel lists them (e.g. '0-71')."""
        with open(f'/sys/devices/system/node/node{node}/cpulist') as f:
            return f.read().strip()

    def numa_cpus(self) -> list[tuple[int, list[int]]]:
        """Return (node, CPUs) for each NUMA node with CPUs this process may run on."""
        allowed = os.sched_getaffinity(0)
        nodes = []
        for path in glob.glob('/sys/devices/system/node/node[0-9]*'):
            node = int(os.path.basename(path)[4:])
            cpus = [c for c in _parse_cpulist(self.cpulist(node)) if c in allowed]
            if cpus:
                nodes.append((node, sorted(cpus)))
        return sorted(nodes)

    def ranges(self, ntasks: int, nthreads: int) -> tuple[str, str]:
        """Return per-rank CPU ranges and NUMA nodes as colon lists ('0-3:4-7:...', '0:0:...').

        Ranks are spread evenly over the NUMA nodes, block by block, and each
        rank gets nthreads contiguous CPUs inside one node.
        """
        nodes = self.numa_cpus()
        if not nodes or ntasks % len(nodes):
            raise ValueError(f'{ntasks} ranks do not spread evenly over {len(nodes)} NUMA nodes')
        per_node = ntasks // len(nodes)
        cpus, mems = [], []
        for node, node_cpus in nodes:
            if per_node * nthreads > len(node_cpus):
                raise ValueError(f'{per_node} x {nthreads} threads exceed the {len(node_cpus)} CPUs of NUMA node {node}')
            for r in range(per_node):
                chunk = node_cpus[r * nthreads:(r + 1) * nthreads]
                if chunk[-1] - chunk[0] != len(chunk) - 1:
                    raise ValueError(f'CPUs {chunk[0]}-{chunk[-1]} of NUMA node {node} are not contiguous')
                cpus.append(f'{chunk[0]}-{chunk[-1]}')
                mems.append(str(node))
        return ':'.join(cpus), ':'.join(mems)

    def _meminfo(self) -> int:
        total = 0
        for node in glob.glob('/sys/devices/system/node/node[0-9]*'):
            with open(os.path.join(node, 'cpulist')) as f:
                if not f.read().strip():
                    continue
            with open(os.path.join(node, 'meminfo')) as f:
                for line in f:
                    if 'MemTotal:' in line:
                        total += int(line.split()[3]) * 1024
        return total

    def _topology(self) -> dict:
        numa = 0
        sockets = 0
        smt = 1

        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout

        for line in out.splitlines():
            if 'Socket(s):' in line:
                sockets = int(line.split(':')[1].strip())
            elif 'NUMA node(s):' in line:
                numa = int(line.split(':')[1].strip())
            elif 'Thread(s) per core:' in line:
                smt = int(line.split(':')[1].strip())

        return {'sockets': sockets, 'numa': numa, 'smt': smt}

    def info(self) -> None:
        log.info(
            "CPU: %s / Vendor: %s / Cores: %d / Threads: %d / Sockets: %d / NUMA: %d / Memory: %d GB",
            self.name, self.vendor, self.cores, self.threads, self.sockets, self.numa,
            int(self.memory / 1024**3)
        )


def _parse_cpulist(text: str) -> list[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    cpus = []
    for part in text.split(','):
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-')
            cpus += range(int(lo), int(hi) + 1)
        else:
            cpus.append(int(part))
    return cpus
