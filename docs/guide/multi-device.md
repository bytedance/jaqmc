# Multi-Device

If you have multiple GPUs on one machine, JaQMC will use all of them automatically — no configuration needed. This page explains what happens under the hood, and how to scale to multiple machines when you need to.

## Single Node, Multiple GPUs

Just run your workflow as usual:

```bash
jaqmc molecule train
```

JaQMC logs what it finds at startup:

```
Starting QMC with 4 local XLA devices across 1 processes.
```

If you want to use only specific GPUs, set `CUDA_VISIBLE_DEVICES` before running:

```bash
CUDA_VISIBLE_DEVICES=0,2 jaqmc molecule train
```

### How walkers are distributed

`workflow.batch_size` is the total number of walkers. They are split evenly across GPUs — so with `batch_size=4096` on 4 GPUs, each GPU handles 1024 walkers.

**Don't increase the batch size just because you have more GPUs.** The batch size controls the statistical quality of each VMC step (more walkers = lower variance in the energy estimate). Picking a batch size is a physics decision, not a hardware one. More GPUs make each step *faster*, but the batch size should stay the same.

## Multi-Host (Multi-Node) Training

When a single machine isn't enough, you can spread the work across multiple machines. Each machine runs one JaQMC process, and they coordinate through JAX's distributed runtime. This is most useful when you need more GPUs than a single node has. Additional machines add inter-node communication overhead (synchronizing gradients and statistics after every step), which can cancel out the speedup for systems that already fit on one machine.

`workflow.batch_size` is still the total number of walkers across the entire run and must be divisible by the total number of JAX devices (`num_processes * local_device_count`, raising `ValueError` otherwise). Each process gets `batch_size / num_processes` walkers, which are then [split further across its local GPUs](#how-walkers-are-distributed).

### Shared storage

Multi-host runs need a filesystem that every node can see. JaQMC never transfers files between processes; each process reads what it needs directly from disk. The `save_path` and any configured `restore_path` or `source_path` therefore belong on shared storage, such as an NFS-mounted home or scratch directory. A node-local `save_path` won't fail during the run itself, but the checkpoints written there stay on one node's disk, and on a cluster the next job may land on different nodes and find nothing to restore.

During a save, JaQMC gathers the full state from all processes, and process 0 writes a single checkpoint file. On startup, every process opens that file itself and the data is redistributed to match the current device layout, so the next run can use a different number of nodes, GPUs per node, or both: a run trained on 4 nodes can resume on 2 (or 1) without conversion.

Molecule and solid runs also read an input file at startup: the orbital reference (`reference.npz`). Like the checkpoint file, it must be readable from every node; if the reference is auto-generated, process 0 runs the solver while the other processes wait and then read the resulting file. The [molecule](../systems/molecule/reference.md) and [solid](../systems/solid/reference.md) reference pages give the details.

(launching-on-clusters)=
## Launching on Clusters

Under SLURM (`srun`) or Open MPI (`mpirun`), JaQMC detects the coordinator address, total process count, and process ID from the launcher's environment variables automatically, so no `distributed.*` flags are needed.

### SLURM

A typical `sbatch` script for 2 nodes with 4 GPUs each. We run one JaQMC process per node, and each process uses all 4 GPUs on that node:

```bash
#!/bin/bash
#SBATCH --job-name=jaqmc-train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00

srun jaqmc molecule train --yml my_system.yml
```

```{note}
The script above uses `--ntasks-per-node=1`, so each SLURM task is one JaQMC process that sees all GPUs on its node. If your cluster requires one task per GPU instead, set `--ntasks-per-node` to the GPU count and bind each task to a single GPU (for example with `--gpus-per-task=1` or `CUDA_VISIBLE_DEVICES`).
```

### Open MPI

With Open MPI, pass a hostfile listing the allocated nodes and `-N 1` to launch one JaQMC process per node:

```bash
# hosts.txt lists the 2 allocated nodes, one per line
mpirun -np 2 -N 1 --hostfile hosts.txt jaqmc molecule train --yml my_system.yml
```

### Manual launch

If you are not using SLURM or Open MPI, run the command on each machine yourself and pass the `distributed.*` keys (see <project:#distributed-runtime>) so the processes can find each other:

```bash
# Machine 0 (coordinator at 192.168.1.10)
jaqmc molecule train --yml my_system.yml \
  distributed.coordinator_address=192.168.1.10:1234 \
  distributed.num_processes=2 \
  distributed.process_id=0

# Machine 1
jaqmc molecule train --yml my_system.yml \
  distributed.coordinator_address=192.168.1.10:1234 \
  distributed.num_processes=2 \
  distributed.process_id=1
```

(programmatic-multi-host)=
## Programmatic (API) Usage

The CLI handles distributed initialization automatically. API callers create a
workflow and initialize its process-wide settings before invocation:

```python
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow

workflow = MoleculeTrainWorkflow.from_config(my_config_dict)
workflow.initialize_runtime()  # applies logging/JAX flags and optional distributed init
workflow()
```

JAX and distributed settings can both be configured from the root config:

```yaml
jax:
  enable_x64: true
  default_matmul_precision: highest

distributed:
  wait_second_before_connect: 5.0
```

JAX requires distributed initialization to happen before process- or device-dependent runtime setup. In JaQMC, {meth}`~jaqmc.workflow.Workflow.initialize_runtime` applies logging and JAX-global flags first, then initializes the distributed runtime so that all startup settings apply before any device-dependent setup.

## Simulating Multiple Devices in Tests

To test multi-device behavior on a CPU-only machine, use the `--n-cpu-devices` flag:

```bash
pytest --n-cpu-devices=4
```

This creates 4 logical CPU devices that behave like separate accelerators, so you can verify sharding and communication without needing real GPUs.
