.. _kw_nvt_batch:

:attr:`nvt_batch`
=================

Use this command on the first effective line of ``run.in`` in the experimental
``gpumd-wpe`` NVT mode::

  nvt_batch 41 .
  potential nep.txt
  velocity 300
  time_step 0.25
  ensemble nvt_lan 300 300 100
  dump_thermo 200
  dump_xyz 2000 trajectory.xyz
  dump_restart 20000
  run 20000

The first argument is the maximum number of physical trajectories per batch
(1 through 128). All trajectories use one potential file. GPUMD groups
structures by atom count, uses each structure's own fixed lattice and periodic
boundaries, and evolves the trajectories with separate Langevin random streams.
An odd force queue is padded with a copy of the last configuration. The padding
has its own force buffers and contributes no trajectory or output.

With a directory as the second argument, GPUMD reads ``model.xyz`` in each
direct child directory that contains one, in filename order. The example writes
``trajectory.xyz``, ``thermo.out``, and ``restart.xyz`` in each such directory.
Alternatively, use a single multi-frame extended XYZ input::

  nvt_batch 41 structures.xyz

Each frame is an independent starting structure. Outputs for frame 1 are in
``structures.xyz.frames/frame_000001/``, and so on. Supply a lattice and ordinary
GPUMD model properties for each frame. Input velocities and masses are retained
when present. Frames without velocities receive a separate velocity
initialization at the temperature specified by ``velocity`` (300 K by default).
Use, for example, ``velocity 300 seed 12345`` for reproducible initial velocities
and thermostat noise with the same ordered inputs. Missing masses use the
GPUMD element masses. A restart continues from the saved coordinates and
velocities; a ``velocity`` command is not required. Without an explicit seed,
the thermostat starts a newly seeded noise stream. With a fixed seed and the
same ordered inputs, the thermostat replays its stream from the beginning.
The random-generator state is not saved in the restart, so continuing the
phase-space state does not reproduce an uninterrupted trajectory step by step.
Use ``dump_xyz 2000 trajectory.xyz velocity force potential`` to include those
per-atom properties. The trajectory and thermo files append across runs.
The batch output supports ordinary wrapped positions, masses, velocities,
forces, energies, virials and GPUMD group labels. Charge, BEC and unwrapped
positions are currently unsupported in batch XYZ output.

GPUMD requests WPE's PIMD force queue on one GPU and supplies a separate
geometry and output buffers for each lane. At the initial geometry of each
queued batch it also requests individual WPE evaluations and compares the
per-atom force, potential energy and virial components. A component difference
larger than ``0.001 + 0.0001 * abs(single)`` (eV/angstrom for force, eV for energy
and virial) stops the run. This checks the initial geometry. The execution
policy and throughput for a given set of cells depend on the WPE library and
model and can be measured using a GPU profiler.
