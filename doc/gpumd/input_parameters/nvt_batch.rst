.. _kw_nvt_batch:

:attr:`nvt_batch`
=================

Use this command on the first effective line of ``run.in`` in either standard
``gpumd`` or ``gpumd-wpe``::

  nvt_batch 41 .
  potential nep.txt
  velocity 300
  time_step 0.25
  ensemble nvt_lan 300 300 100
  dump_thermo 200
  dump_xyz 2000 trajectory.xyz
  dump_restart 20000
  run 20000

For example, successive NVT and NVE runs can each monitor proton hopping::

  nvt_batch 32 structures.xyz
  potential nep.txt
  time_step 0.25
  ensemble nvt_lan 300 300 100
  compute_proton_hopping 50 1.15 0.10 100
  run 100000
  ensemble nvt_lan 300 300 100
  compute_proton_hopping 50 1.15 0.10 100
  run 100000
  ensemble nve
  compute_proton_hopping 50 1.15 0.10 100
  compute_hac 10 1000 10
  hac_terms on
  run 100000

Hopping state and counters reset for each run; output files receive a new
segment. Choose hopping thresholds and sampling intervals for the system.
Append ``detail`` or ``detail geometry`` for candidate segments and optional
event geometry. A fixed positive time step is required. See
:ref:`kw_npt_batch` for file formats, segment metadata and replay limitations.

After one or more NVT runs, an optional final NVE run continues each lane from
its current positions and velocities.

``compute_hac`` and ``hac_terms`` are optional; HAC output is written as
``hac.out`` and, when enabled, ``hac_terms.out`` in each case directory.
Existing HAC output files are overwritten. Each
lane uses its final NVT target temperature for the conductivity normalization.
The NVE stage must be last and is unavailable under ``npt_batch``.

For mixed NVT/NPT stages and per-case ``batch_temperature`` ramps, see
:ref:`kw_npt_batch`.

The first argument is optional and sets the maximum number of physical
trajectories per batch (1 through 65535; default 128). All trajectories use one
potential file. The native backend supports ``nep4``, ``nep4_zbl``,
``nep4_charge1/2``, and ``nep4_zbl_charge1/2``. Trajectories may have
different cells (including triclinic lattices), species orders, and atom counts.
Each has its own lattice, neighbor list, and Langevin random stream. qNEP
trajectories also have separate charge-neutrality constraints and PPPM/Ewald
electrostatics, and require periodic boundaries in all three directions.
Non-charge NEP trajectories may have different periodic boundaries.
In WPE builds, qNEP charge1/charge2 batches, including ZBL and single cases,
default to native evaluation. Size grouping in NVT/NPT retains each case's
random stream and output mapping.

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

With a NetCDF-enabled build, ``dump_netcdf 2000 trajectory.nc`` writes one
NetCDF trajectory per case. The WPE build enables it with ``USE_NETCDF=1``
and requires NetCDF-C. Batch NetCDF supports the same quantities as batch XYZ;
charge, BEC and unwrapped positions are unsupported. Wildcard filenames are
not supported for batch NetCDF.

In ``gpumd-wpe``, homogeneous non-qNEP batches (at most 128 trajectories with identical
atom counts, cells, periodic boundaries, and per-atom type order) use WPE's
PIMD force queue with single-cell cross-checks at evaluations 1, 2, 11, 101,
and every ``GPUMD_WPE_BATCH_CHECK_INTERVAL`` evaluations (default 10000).
Set the environment variable to 0 to skip all reference evaluations.
Each real trajectory has a fresh independent single-cell reference; force,
per-atom potential and atomic virial errors are compared on the GPU. The
comparison summary is written to ``batch_diagnostics.out``. A single trajectory
uses an ordinary WPE force evaluation.

To select native batch force evaluation explicitly, including for homogeneous
or single-trajectory batches, append ``native`` to the command::

  nvt_batch 41 structures.xyz native
  nvt_batch structures.xyz native

This can be used when WPE's PIMD queue rejects a periodic cell. Native model
restrictions apply, including the exclusion of charge3 models. To disambiguate
a source whose name begins with a digit or a sign followed by a digit from a
batch size, prefix it with ``./`` in the default-width form.

Standard ``gpumd`` uses the native batch backend. In ``gpumd-wpe``, batches
incompatible with the WPE queue, including batches differing in cell, periodic
boundaries, atom count or species order, or larger than 128 lanes, use the
native backend at 1x physical atom count without 27x halo packing. Native model
restrictions also apply to this fallback, so charge3 is not supported there.
For ``qNEP`` models with ``kspace pppm``,
trajectories with matching PPPM mesh dimensions share batched FFTs while
distinct mesh dimensions execute concurrently on separate GPU streams; with
``kspace ewald``, each trajectory uses its own independent reciprocal-space
vectors and structure factors.
