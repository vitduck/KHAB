#!/usr/bin/env python3
from __future__ import annotations

import os

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from socket import gethostname
from typing import Any, ClassVar, Optional

from ClusterShell.NodeSet import NodeSet


@dataclass
class MPI(ABC):
    """MPI launcher base class.

    Each subclass binds ranks the way its own launcher does (options, env
    vars, or both). Only nnodes, ntasks (ranks per node) and nthreads are
    read from the spec.

    env     — extra env vars, passed as is
    extra   — extra launcher options, passed as is
    verbose — if true, the launcher prints its rank bindings
    """

    launcher: ClassVar[str] = ''

    hostlist: list[str] = field(
        default_factory=lambda: list(
            NodeSet(os.environ.get("SLURM_NODELIST", gethostname()))
        )
    )
    env:     dict[str, str] = field(default_factory=dict)
    extra:   list[str] = field(default_factory=list)
    verbose: bool = False

    def build_cmd(self, spec) -> list:
        """Return the launcher command as a list of logical tokens.

        Each element is one logical token — flag and value may be grouped
        (e.g. ['--host', 'node1:4']) so fmt_cmd renders them together.
        """
        return [self.launcher] + self._options(spec) + self.extra

    def run_env(self, spec) -> dict[str, str]:
        """Env vars this launcher needs; benchmark() applies them with spec.env."""
        return dict(self.env)

    def _hosts(self, spec) -> list[str]:
        return self.hostlist[:spec.nnodes]

    @abstractmethod
    def _options(self, spec) -> list:
        """Return the launcher options for one spec."""


@dataclass
class OpenMPI(MPI):
    """OpenMPI launcher.

    bind  — passed to --bind-to  (e.g. 'socket', 'core', 'none')
    map   — passed to --map-by   (e.g. 'socket', 'node')
    mca   — dict of MCA key/value pairs
    verbose — if true, adds --report-bindings
    """

    launcher: ClassVar[str] = 'mpirun'

    bind:    Optional[str] = None
    map:     Optional[str] = None
    mca:     dict[str, Any] = field(default_factory=dict)

    def _options(self, spec) -> list:
        cmd = []

        # Host
        cmd += [['--host', ','.join(f'{h}:{spec.ntasks}' for h in self._hosts(spec))]]

        # Bind
        if self.bind:
            cmd += [['--bind-to', self.bind]]

        # Map
        if self.map:
            if spec.nthreads > 1:
                cmd += [['--map-by', f'{self.map}:PE={spec.nthreads}']]
            else:
                cmd += [['--map-by', self.map]]

        # MCA parameters
        for key, value in self.mca.items():
            cmd += [['--mca', key, str(value)]]

        # Environment, not forwarded to remote nodes without -x (value taken from mpirun's env)
        for key in {**spec.env, **self.run_env(spec)}:
            cmd += [['-x', key]]

        # Verbosity
        if self.verbose:
            cmd += ['--report-bindings']

        return cmd


@dataclass
class IntelMPI(MPI):
    """Intel MPI launcher (mpirun, a wrapper around mpiexec.hydra).

    pin        — I_MPI_PIN (False leaves binding to the caller, e.g. numactl)
    pin_domain — I_MPI_PIN_DOMAIN ('omp': one domain of OMP_NUM_THREADS per rank)
    pin_cell   — I_MPI_PIN_CELL ('core': count the domain in physical cores, not SMT threads)
    verbose    — if true, sets I_MPI_DEBUG=4 (pin map at startup)
    """

    launcher: ClassVar[str] = 'mpirun'

    pin:        bool = True
    pin_domain: str = 'omp'
    pin_cell:   str = 'core'

    def run_env(self, spec) -> dict[str, str]:
        env = {'I_MPI_PIN': '1' if self.pin else '0'}
        if self.pin:
            env['I_MPI_PIN_DOMAIN'] = self.pin_domain
            env['I_MPI_PIN_CELL'] = self.pin_cell
        if self.verbose:
            env['I_MPI_DEBUG'] = '4'
        return {**env, **self.env}

    def _options(self, spec) -> list:
        return [
            ['-n', str(spec.nnodes * spec.ntasks)],
            ['-ppn', str(spec.ntasks)],
            ['-hosts', ','.join(self._hosts(spec))],
        ]


@dataclass
class Slurm(MPI):
    """Slurm launcher (srun), for cray-mpich or any MPI built with Slurm PMI.

    cpu_bind     — passed to --cpu-bind ('cores', 'threads', 'none', ...)
    distribution — passed to --distribution (e.g. 'block:block')
    mem_bind     — passed to --mem-bind (e.g. 'local')
    plugin       — passed to --mpi (e.g. 'cray_shasta', 'pmix', 'pmi2'); None uses the site default
    overlap      — if true, adds --overlap (step shares CPUs with other steps)
    verbose      — if true, prefixes --cpu-bind with 'verbose,'

    --cpus-per-task is set from nthreads when nthreads > 0: srun does not
    inherit it from the allocation, and without it OpenMP threads share one
    core. With nthreads 0 (e.g. GPU HPL) it is left out, so each task may use
    every CPU of the allocation; --cpus-per-task 1 would confine the whole
    step to ntasks CPUs.
    """

    launcher: ClassVar[str] = 'srun'

    cpu_bind:     str = 'cores'
    distribution: Optional[str] = None
    mem_bind:     Optional[str] = None
    plugin:       Optional[str] = None
    overlap:      bool = False

    def _options(self, spec) -> list:
        cmd = [
            ['--nodes', str(spec.nnodes)],
            ['--ntasks-per-node', str(spec.ntasks)],
        ]

        # Threads
        if spec.nthreads:
            cmd += [['--cpus-per-task', str(spec.nthreads)]]

        # Bind
        if self.cpu_bind:
            bind = f'verbose,{self.cpu_bind}' if self.verbose else self.cpu_bind
            cmd += [['--cpu-bind', bind]]

        # Distribution
        if self.distribution:
            cmd += [['--distribution', self.distribution]]

        # Memory
        if self.mem_bind:
            cmd += [['--mem-bind', self.mem_bind]]

        # Plugin
        if self.plugin:
            cmd += [['--mpi', self.plugin]]

        # Overlap
        if self.overlap:
            cmd += ['--overlap']

        return cmd
