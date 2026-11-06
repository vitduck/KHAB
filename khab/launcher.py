#!/usr/bin/env python3
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Launcher(ABC):
    bin: str = ''

    @abstractmethod
    def build_cmd(self, spec) -> list[list[str]]:
        """Return command as a nested list of token groups.

        Each inner list is one logical sub-command (env vars, mpirun,
        singularity + wrapper, etc.). The nesting drives fmt_cmd indentation
        and is flattened by sys_cmd for subprocess execution.
        """

    def run_env(self, spec) -> dict[str, str]:
        """Env vars the launcher itself needs (e.g. MPI pinning).

        benchmark() merges them with spec.env and passes both to the run.
        """
        return {}
