#!/usr/bin/env python3
from __future__ import annotations

import dataclasses
import datetime
import itertools
import os
import time
import yaml

from dataclasses import dataclass, field
from socket import gethostname
from typing import Any, ClassVar, Iterator

from ClusterShell.NodeSet import NodeSet
from cpu import CPU
from gpu import GPU
from launcher import Launcher
from plot import plot_power
from power import SOURCES as POWER_SOURCES, Power
from report import report, write_power, write_results
from rich.console import Console, Group
from rich.live import Live
from rich.progress import Progress, ProgressColumn, Task, TextColumn
from rich.text import Text
from util import err_path, fmt_cmd, sys_cmd

__all__ = [
    'RunSpec', 'BmtResult', 'BmtConfig',
    'Launcher',
    'benchmark', '_run', 'report',
]

_loglevel = os.environ.get('LOGLEVEL', '').upper()

def _as_list(v: Any) -> list:
    """Normalize a scalar-or-list config field to a list.
    Supports both scalar and list in YAML fields, e.g. `threads: 8` and `threads: [8, 16, 32]`
    """
    return v if isinstance(v, list) else [v]

def _fmt_point(point: dict) -> str:
    return ' '.join(f'{key}={value}' for key, value in point.items() if key != 'extra_env' and value is not None)

@dataclass(frozen=True)
class RunSpec:
    nnodes: int = 1
    ntasks: int = 1
    ngpus: int = 0
    nthreads: int = 0
    extra_env: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def env(self) -> dict[str, str]:
        base = {}
        if self.nthreads:
            base['OMP_NUM_THREADS'] = str(self.nthreads)
        if self.ngpus:
            base['CUDA_VISIBLE_DEVICES'] = ','.join(str(i) for i in range(self.ngpus))
        return {**base, **self.extra_env}

@dataclass
class BmtResult:
    spec: RunSpec
    output: str
    walltime: float
    config: Any = field(default=None, repr=False)
    metrics: dict[str, Any] = field(default_factory=dict)
    status: str = 'PASSED'
    power: dict[str, Any] = field(default_factory=dict)

@dataclass
class BmtConfig:
    name: ClassVar[str] = 'KHIB'
    version: ClassVar[str] = '0.6'

    # spec built for each sweep point
    spec_cls: ClassVar[type] = RunSpec
    # sweep entries, outermost first: a name is an independent axis,
    # a tuple of names is a tied group (zipped, same length)
    sweep: ClassVar[list] = ['nnodes', 'ntasks', 'ngpus', 'nthreads']

    bin: str
    outdir: str
    variant: str = ''

    key_headers: list = field(default_factory=list)
    metric_headers: list = field(default_factory=list)

    nnodes: int | list[int] = 1
    ntasks: int | list[int] = 1
    ngpus: int | list[int] = 0
    nthreads: int | list[int] = 0

    launcher: Launcher = field(default_factory=Launcher)
    partition: str = field(default_factory=lambda: os.environ.get('SLURM_JOB_PARTITION', 'NA'))

    # average power of the local node from energy counters: 'nvml', 'cray' or None
    power: str | None = 'nvml'
    # seconds between instantaneous power samples written to <output>.power.csv; None: averages only
    power_interval: float | None = None

    _cpu: CPU = field(init=False, repr=False)
    _gpu: GPU = field(init=False, repr=False)

    # outdir/<YYYYmmdd_HHMMSS>: one per config, so a rerun never mixes with old files
    rundir: str = field(init=False, default='', repr=False)

    # (point, reason) for sweep points rejected by _guard, set by __iter__
    skipped: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self):
        self._cpu = CPU()
        self._gpu = GPU()

        self._cpu.info()
        self._gpu.info()

        self.rundir = os.path.join(
            self.outdir,
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
        os.makedirs(self.rundir, exist_ok=True)

        self._resolve_defaults()

        self.launcher.bin = self.bin

        if self.power is not None and self.power not in POWER_SOURCES:
            raise ValueError(f"power must be one of {POWER_SOURCES} or None, not {self.power!r}")
        if self.power_interval is not None and self.power_interval <= 0:
            raise ValueError(f"power_interval must be positive or None, not {self.power_interval!r}")

        self._validate_bin()
        self._validate_config()

    def _validate_bin(self) -> None:
        """Check binary exists. Override to skip for container-based benchmarks."""
        if not os.path.isfile(self.bin):
            raise FileNotFoundError(f"Binary not found: {self.bin}")

    def _validate_config(self) -> None:
        """Config-level validation hook — runs once at init after _resolve_defaults.

        Override in subclasses to validate config-level invariants.
        Call super() to chain validation up the hierarchy.
        """

    def _resolve_defaults(self) -> None:
        pass

    def _axis(self, entry: str | tuple) -> list[dict]:
        """One sweep entry as a list of partial points.

        A name reads the config field of that name (scalar or list); a field
        holding a list of dicts gives one point per dict. A tuple of names is
        a tied group: the fields are zipped and must have the same length.
        """
        if isinstance(entry, tuple):
            cols = [_as_list(getattr(self, name)) for name in entry]
            if len({len(col) for col in cols}) != 1:
                lens = ', '.join(f'{name}={len(col)}' for name, col in zip(entry, cols))
                raise ValueError(f"tied fields {entry} need the same length ({lens})")
            return [dict(zip(entry, row)) for row in zip(*cols)]

        values = _as_list(getattr(self, entry))
        if values and isinstance(values[0], dict):
            return [dict(value) for value in values]
        return [{entry: value} for value in values]

    def _derive(self, point: dict) -> None:
        """Fill computed fields of a sweep point in place. Override in subclasses."""

    def _guard(self, point: dict) -> str:
        """Return why a sweep point is an invalid configuration, or '' if valid.

        Invalid points are left out of the sweep and listed in sweep.log.
        Override in subclasses (e.g. VASP KPAR > number of GPUs).
        """
        return ''

    def __iter__(self) -> Iterator[RunSpec]:
        """Sweep points as specs: product of the `sweep` entries, outermost first.

        Each point goes through _derive, then _guard; spec fields that are not
        swept take the config field of the same name. Points rejected by
        _guard are kept in self.skipped with their reason.
        """
        names = [f.name for f in dataclasses.fields(self.spec_cls)]
        self.skipped = []
        for parts in itertools.product(*(self._axis(entry) for entry in self.sweep)):
            point = {}
            for part in parts:
                point.update(part)
            self._derive(point)

            reason = self._guard(point)
            if reason:
                self.skipped.append((point, reason))
                continue

            for name in names:
                if name not in point and hasattr(self, name):
                    point[name] = getattr(self, name)
            spec = self.spec_cls(**{key: value for key, value in point.items() if key in names})
            self._validate(spec)
            yield spec

    def preview(self) -> None:
        """Print the sweep points and the skipped ones without running anything."""
        specs = list(self)
        names = [f.name for f in dataclasses.fields(self.spec_cls) if f.name != 'extra_env']
        rows = [names] + [[str(getattr(spec, name)) for name in names] for spec in specs]
        widths = [max(len(row[i]) for row in rows) for i in range(len(names))]
        for row in rows:
            print('  '.join(f'{value:>{width}}' for value, width in zip(row, widths)))
        print(f'{len(specs)} runs, {len(self.skipped)} skipped')
        for point, reason in self.skipped:
            print(f'skipped {_fmt_point(point)}: {reason}')

    def _validate(self, spec: RunSpec) -> None:
        if spec.ngpus > self._gpu.count:
            raise ValueError(f"Requested {spec.ngpus} GPUs but only {self._gpu.count} available")

    def to_yaml(self, path: str) -> None:
        data = {
            'benchmark': type(self).__name__,
            'bin': self.bin,
            'outdir': self.outdir,
            'nnodes': self.nnodes,
            'ntasks': self.ntasks,
            'ngpus': self.ngpus,
            'nthreads': self.nthreads,
            'power': self.power,
            'power_interval': self.power_interval,
        }

        data.update(self._yaml_extra())

        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def _yaml_extra(self) -> dict:
        return {}

    @classmethod
    def from_yaml(cls, path: str) -> BmtConfig:
        with open(path) as f:
            data = yaml.safe_load(f)

        data.pop('benchmark', None)

        return cls(**data)

    def parse(self, output_path: str) -> dict[str, Any]:
        return {}

    def validate(self, output_path: str) -> str:
        """Check the run's own validation after a zero exit code.

        Return 'PASSED', 'FAILED' or 'WARN' (optionally 'WARN:<reason>').
        Override in subclasses (e.g. STREAM 'Solution Validates').
        """
        return 'PASSED'

    def _pre_run(self, spec: RunSpec, n: int, output_path: str) -> None:
        """Pre-run hook called just before each repeat. Override in subclasses
        for benchmark-specific setup (e.g. writing INCAR for VASP).
        """

    def _post_run(self, spec: RunSpec, n: int, output_path: str) -> None:
        """Post-run hook called after each repeat. Override in subclasses for
        benchmark-specific archiving (e.g. copying OUTCAR, OSZICAR for VASP).
        """

    def _node(self, spec: RunSpec) -> str:
        """Node(s) the run uses: short hostname, or folded SLURM_NODELIST head for multi-node runs."""
        if spec.nnodes <= 1:
            return gethostname().split('.')[0]
        nodes = list(NodeSet(os.environ.get('SLURM_NODELIST', gethostname().split('.')[0])))
        return str(NodeSet.fromlist(nodes[:spec.nnodes]))

    def _output_path(self, spec: RunSpec, n: int, outdir: str) -> str:
        tag = f"n{spec.nnodes}_t{spec.ntasks}_c{spec.nthreads}_g{spec.ngpus}"
        return os.path.join(outdir, f"{self.name}-{self._node(spec)}-{tag}.out.{n}")

_console = Console(stderr=True, no_color=True, highlight=False)

class _BlockBarColumn(ProgressColumn):
    """Neutral block-style progress bar using the old tqdm visual style."""

    def __init__(self, width: int = 33):
        super().__init__()
        self.width = width

    def render(self, task: Task) -> Text:
        if task.total:
            ratio = min(1.0, max(0.0, task.completed / task.total))
        else:
            ratio = 0.0
        done = int(self.width * ratio)
        return Text('█' * done + '░' * (self.width - done))

def _make_progress() -> Progress:
    return Progress(
        _BlockBarColumn(width=33),
        TextColumn('{task.completed}/{task.total}'),
        TextColumn('{task.description}'),
        console=_console,
    )

def _fmt_env(env: dict[str, str]) -> str:
    return '\n'.join(f'{key}={value}' for key, value in env.items())

def _render_status(progress: Progress, command: str = '', output: str = '', env: str = '') -> Group:
    blocks = [progress]
    if env:
        blocks.extend([
            Text(''),
            Text('[env]'),
            Text(env),
        ])
    if command:
        blocks.extend([
            Text(''),
            Text('[command]'),
            Text(command),
        ])
    if output:
        blocks.extend([
            Text(''),
            Text('[output]'),
            Text(output),
        ])
    return Group(*blocks)

def _failure_message(rc: int, output_path: str, command: str) -> str:
    return (
        f'Command failed with exit code {rc}.\n\n'
        f'stdout: {output_path}\n'
        f'stderr: {err_path(output_path)}\n\n'
        f'Inspect the stderr file for runtime error details.'
    )

def _run(
    specs: list,
    work_fn,
    desc: str,
    cmd_fn=None,
    path_fn=None,
) -> None:
    """Progress-tracked executor for fire-and-forget steps (prep steps).

    Args:
        specs:   list of spec objects to iterate over.
        work_fn: callable(spec) — executes the step; return value ignored.
        desc:    progress bar label.
        cmd_fn:  optional callable(spec) -> Command, for [command] display.
        path_fn: optional callable(spec) -> str, for [output] display.
    """
    progress = _make_progress()
    task = progress.add_task(desc, total=len(specs))
    command = ''
    output_path = ''

    with Live(
        _render_status(progress, command, output_path),
        console=_console,
        refresh_per_second=4,
        transient=False,
    ) as live:
        for spec in specs:
            if cmd_fn is not None:
                command = fmt_cmd(cmd_fn(spec))
            if path_fn is not None:
                output_path = str(path_fn(spec))
            live.update(_render_status(progress, command, output_path))

            work_fn(spec)

            progress.advance(task)
            live.update(_render_status(progress, command, output_path))

def benchmark(config: BmtConfig, repeats: int = 1, desc: str = None, stop_on_error: bool = False) -> list[BmtResult]:
    """Run a benchmark sweep, collecting timed results.

    Every run gives one result with a status: 'FAILED(rc=N)' for a non-zero
    exit code, otherwise what config.validate() returns. Failed runs are
    recorded and the sweep goes on.

    Args:
        config:        BmtConfig instance defining the sweep.
        repeats:       number of times to repeat each spec.
        desc:          progress bar label; defaults to 'name (variant)'.
        stop_on_error: raise on the first non-zero exit code instead.
    """
    results: list[BmtResult] = []
    specs = list(config)
    total = len(specs) * repeats

    outdir = config.rundir
    if not os.access(outdir, os.W_OK):
        raise PermissionError(f"Output directory not writable: {outdir}")

    config.to_yaml(os.path.join(outdir, 'config.yaml'))

    # invalid configurations are left out of the sweep, not fatal
    if config.skipped:
        with open(os.path.join(outdir, 'sweep.log'), 'w') as fh:
            for point, reason in config.skipped:
                fh.write(f'skipped {_fmt_point(point)}: {reason}\n')
        _console.print(f'{len(config.skipped)} sweep points skipped, see {os.path.join(outdir, "sweep.log")}')

    if desc is None:
        desc = f'{config.name} ({config.variant})' if config.variant else config.name

    def _work(spec):
        cmd = config.launcher.build_cmd(spec)
        # env for the run only, never written to os.environ
        env = {**spec.env, **config.launcher.run_env(spec)}
        for n in range(1, repeats + 1):
            output_path = config._output_path(spec, n, outdir)
            live.update(_render_status(progress, fmt_cmd(cmd), output_path, _fmt_env(env)))

            config._pre_run(spec, n, output_path)
            if meter is not None:
                meter.start(trace=f'{output_path}.power.csv')
            start = time.perf_counter()
            rc = sys_cmd(cmd, output_path, env=env)
            walltime = time.perf_counter() - start
            power = meter.stop() if meter is not None else {}
            # plot the power trace next to it, skipped without matplotlib
            if os.path.isfile(f'{output_path}.power.csv'):
                plot_power(f'{output_path}.power.csv')

            if rc != 0:
                live.update(_render_status(progress, fmt_cmd(cmd), output_path, _fmt_env(env)))
                if stop_on_error:
                    raise RuntimeError(_failure_message(rc, output_path, fmt_cmd(cmd)))
                live.console.print(_failure_message(rc, output_path, fmt_cmd(cmd)) + '\n')
                status = f'FAILED(rc={rc})'
            else:
                status = config.validate(output_path)

            results.append(BmtResult(
                spec=spec,
                output=output_path,
                walltime=walltime,
                config=config,
                metrics=config.parse(output_path),
                status=status,
                power=power,
            ))
            config._post_run(spec, n, output_path)
            progress.advance(task)
            live.update(_render_status(progress, fmt_cmd(cmd), output_path, _fmt_env(env)))

            if n < repeats:
                time.sleep(5)

    # power is read on this node only, before and after each run
    meter = Power(config.power, config.power_interval) if config.power is not None else None

    progress = _make_progress()
    task = progress.add_task(desc, total=total)

    with Live(
        _render_status(progress),
        console=_console,
        refresh_per_second=4,
        transient=False,
    ) as live:
        for spec in specs:
            _work(spec)

    write_results(results, os.path.join(outdir, 'results.txt'))
    if meter is not None:
        node = gethostname().split('.')[0]
        if not write_power(results, os.path.join(outdir, 'power.txt'), config.power, node):
            _console.print(f'power: no {config.power} counters on {node}, no power.txt')

    return results
