#!/usr/bin/env python3
from __future__ import annotations

import os

from statistics import mean
from typing import Any, Literal

from cpu import CPU
from env import module_list
from gpu import GPU


def fmt(v: Any) -> str:
    """Floats to 4 significant digits (trailing zeros kept), whole numbers from 1000 up."""
    if isinstance(v, float):
        return f'{v:.0f}' if abs(v) >= 1000 else f'{v:#.4g}'
    return str(v)


def _to_float(v: Any) -> float | None:
    """Return v as a float, or None for text such as PASSED."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _resolve(result, header: str) -> Any:
    """Resolve a header name to a value from status, spec fields then metrics."""
    if header == 'status':
        return result.status
    spec = result.spec
    if hasattr(spec, header):
        return getattr(spec, header)
    return result.metrics.get(header, '')


def _is_numeric_cell(cell: str) -> bool:
    if cell in ('', '-'):
        return True
    return _to_float(cell) is not None


def _format_lines(rows: list[list[str]], right: list[bool]) -> list[str]:
    """Rows of strings as lines, each column as wide as its widest cell."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(right))]
    lines = []
    for row in rows:
        cells = [cell.rjust(w) if r else cell.ljust(w) for cell, w, r in zip(row, widths, right)]
        lines.append('  '.join(cells).rstrip())
    return lines


def _label_outputs(outdir: str) -> list[list[str]]:
    return [[os.path.join(outdir, f)] for f in sorted(os.listdir(outdir))]


def _info_lines(outdir: str, cpu: CPU, gpu: GPU) -> list[str]:
    modules = module_list()
    hw = [['host', os.uname().nodename], ['cpu', f"{cpu.sockets} x {cpu.name}"]]
    if gpu.count > 0:
        hw.append(['gpu', f"{gpu.count} x {gpu.name}"])
    if modules:
        hw.append(['env', modules])

    lines = ['', '[info]']
    lines += _format_lines(hw, [False, False])
    lines += ['', '[outputs]']
    lines += _format_lines(_label_outputs(outdir), [False])
    lines += ['']
    return lines


def _make_data_row(row: list, n_keys: int, show_keys: bool, idx: str) -> list[str]:
    """Build one data row.

    show_keys=True  — first repeat: all key columns shown.
    show_keys=False — subsequent repeats: key columns blank.
    idx             — repeat index string ("1", "2", …).
    """
    key_cells = [fmt(row[i]) for i in range(n_keys)] if show_keys else [''] * n_keys
    metric_cells = [fmt(row[i]) for i in range(n_keys, len(row))]
    return key_cells + [idx] + metric_cells


def _make_summary_rows(grp: list, headers: list[str], n_keys: int) -> list[list[str]]:
    """Mean over the runs that did not fail; status shows ok/total."""
    # failed runs stay in the table but not in the summary
    ok = [row for r, row in grp if not r.status.startswith('FAILED')]
    mean_cells = [''] * n_keys + ['mean']
    for i in range(n_keys, len(headers)):
        if headers[i] == 'status':
            mean_cells.append(f'{len(ok)}/{len(grp)}')
            continue
        vals = [_to_float(row[i]) for row in ok]
        numeric = [v for v in vals if v is not None]
        mean_cells.append(fmt(mean(numeric)) if numeric else '')
    return [mean_cells]


def _apply_header_aliases(headers: list[str], aliases: dict[str, str]) -> list[str]:
    return [aliases.get(h, h) for h in headers]


def _table_lines(headers: list[str], table_rows: list[list[str]], n_keys: int) -> list[str]:
    """Header, rule and rows: numeric columns right, text columns left, # right."""
    if not table_rows:
        return []
    right = [i == n_keys or all(_is_numeric_cell(row[i]) for row in table_rows) for i in range(len(headers))]
    lines = _format_lines([headers] + table_rows, right)
    widths = [max(len(row[i]) for row in [headers] + table_rows) for i in range(len(headers))]
    return [lines[0], '  '.join('-' * w for w in widths)] + lines[1:]


def _legend_lines(col_headers: list[str], aliases: dict[str, str], notes: dict[str, str]) -> list[str]:
    active = []
    for header in col_headers:
        alias = aliases.get(header)
        note = notes.get(alias) if alias else None
        if alias and note:
            active.append([alias, note])

    if not active:
        return []

    return ['', '[legend]'] + _format_lines([['key', 'value'], *active], [False, False])


def _build_table(
    results: list,
    rows: list[list],
    key_headers: list[str],
    metric_headers: list[str],
) -> tuple[list[str], list[list[str]], int]:
    # repeats of one configuration share a spec; extra_env is not part of spec equality
    grouped: dict[tuple, list] = {}
    for r, row in zip(results, rows):
        key = (r.spec, tuple(sorted(r.spec.extra_env.items())))
        grouped.setdefault(key, []).append((r, row))

    n_keys = len(key_headers)
    col_headers = key_headers + ['#'] + metric_headers + ['walltime (s)']
    # headers aligned with the row cells (no '#' column in a row)
    row_headers = key_headers + metric_headers + ['walltime (s)']

    table_rows = []
    for grp in grouped.values():
        for i, (_, row) in enumerate(grp):
            table_rows.append(_make_data_row(row, n_keys, show_keys=(i == 0), idx=str(i + 1)))
        if len(grp) > 1:
            table_rows += _make_summary_rows(grp, row_headers, n_keys)

    return col_headers, table_rows, n_keys


def _plain_header(header: str) -> str:
    """'copy (GB/s)' -> 'copy_GBs', 'walltime (s)' -> 'walltime_s'"""
    return header.replace(' (', '_').replace(')', '').replace('/', '').replace(' ', '_')


def _plain_value(v: Any) -> str:
    if isinstance(v, float):
        return f'{v:.6g}'
    text = str(v).replace(' ', '_')
    return text if text else 'NA'


def write_results(results: list, path: str) -> None:
    """Write one whitespace-aligned row per run (every repeat, failed runs included)."""
    if not results:
        return

    config = results[0].config
    keys = config.key_headers
    metrics = config.metric_headers
    headers = [_plain_header(h) for h in keys + ['repeat'] + metrics + ['status', 'walltime (s)', 'node', 'partition', 'output']]

    rows = []
    for r in results:
        repeat = r.output.rsplit('.', 1)[-1]
        values = [_resolve(r, h) for h in keys] + [repeat] + [_resolve(r, h) for h in metrics]
        values += [r.status, r.walltime, config._node(r.spec), config.partition, os.path.basename(r.output)]
        rows.append([_plain_value(v) for v in values])

    widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]
    with open(path, 'w') as f:
        for row in [headers] + rows:
            f.write('  '.join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() + '\n')


CPU_NOTE = {
    'nvml': 'cpu<i>_W = module - GPU (Grace, LPDDR5X and SysIO of the superchip)',
    'cray': 'cpu<i>_W = pm_counters cpu<i>_energy, lower than the nvml value (module - GPU) on the same load',
}


def write_power(results: list, path: str, source: str, node: str) -> bool:
    """Write average power per counter, one row per run, as write_results.

    Returns False and writes nothing when no run has power values.
    """
    cols = []
    for r in results:
        for c in r.power:
            if c not in cols:
                cols.append(c)
    if not cols:
        return False

    keys = results[0].config.key_headers
    # cpu columns differ by source, marked with * and explained in the header
    marked = [_plain_header(c) + ('*' if c.startswith('cpu') else '') for c in cols]
    headers = [_plain_header(h) for h in keys + ['repeat']] + marked + ['output']

    rows = []
    for r in results:
        repeat = r.output.rsplit('.', 1)[-1]
        power = [round(r.power[c], 1) if r.power.get(c) is not None else 'NA' for c in cols]
        values = [_resolve(r, h) for h in keys] + [repeat] + power + [os.path.basename(r.output)]
        rows.append([_plain_value(v) for v in values])

    widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]
    with open(path, 'w') as f:
        f.write(f'# source {source}, node {node}, average power from energy counters read before and after each run\n')
        f.write(f'# * {CPU_NOTE[source]}\n')
        for row in [headers] + rows:
            f.write('  '.join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() + '\n')
    return True




def report(
    results: list,
    sort: bool = False,
    order: Literal['<', '>'] = '<',
) -> None:
    if not results:
        return

    config_ref = results[0].config
    key_headers = config_ref.key_headers
    metric_headers = config_ref.metric_headers + ['status']
    header_aliases = getattr(config_ref, 'header_aliases', {}) or {}
    header_notes = getattr(config_ref, 'header_notes', {}) or {}

    all_headers = key_headers + metric_headers
    rows = [[_resolve(r, h) for h in all_headers] + [r.walltime] for r in results]

    # sort results and rows together so each row keeps its own result
    if sort:
        pairs = sorted(zip(results, rows), key=lambda p: float(p[1][-1]), reverse=(order == '>'))
        results = [r for r, _ in pairs]
        rows = [row for _, row in pairs]

    outdir = os.path.dirname(results[0].output)
    report_path = os.path.join(outdir, 'report.txt')

    lines = _info_lines(outdir=outdir, cpu=config_ref._cpu, gpu=config_ref._gpu)

    col_headers, table_rows, n_keys = _build_table(results, rows, key_headers, metric_headers)
    display_headers = _apply_header_aliases(col_headers, header_aliases)

    lines += ['[result]']
    lines += _table_lines(display_headers, table_rows, n_keys)
    lines += _legend_lines(col_headers, header_aliases, header_notes)
    lines += ['']

    # plain text, no terminal width: wide tables are never cut
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    with open(report_path, 'w') as f:
        f.write(text)
