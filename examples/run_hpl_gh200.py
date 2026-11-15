#!/usr/bin/env python3

from mpi import Slurm
from hpl import HplConfig, HplLauncher, Nvidia
from bmt import benchmark, report

from env import module_purge, module_load, module_list

module_purge()
module_load(['apptainer/1.4.5'])
module_list()

# 4 x GH200 per node, one rank per GPU, srun with Slurm's PMIx starts the container's MPI
cfg = HplConfig(
    outdir = './output',
    nnodes = 1,
    ntasks = 4,
    ngpus = 4,
    mem = ['90%'],
    launcher = HplLauncher(
        mpi = Slurm(plugin='pmix', cpu_bind='none', extra=['--gres=gpu:4']),
        backend = Nvidia(ngc='hpc-benchmarks-25.04.sif'),
    ),
)

results = benchmark(cfg, repeats=3)

report(results)
