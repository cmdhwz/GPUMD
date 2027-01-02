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

Batches can continue from NVT into one or more group-based ``heat_lan``
stages. For example::

  nvt_batch 2 . native
  potential nep.txt
  velocity 300 seed 41
  time_step 0.1
  fix 2
  ensemble nvt_lan 300 300 100
  dump_restart 1000 backups_nvt
  run 1000
  fix 0 2
  ensemble heat_lan 300 100 10 0 1
  compute 0 1 2 temperature
  interface_geometry geometry.in interface
  compute_interface_profile 1 2 no profile.out
  dump_restart 1000 backups_nemd
  run 10000

For a sequence containing ``heat_lan``, append ``wpe`` to select WPE forces
explicitly in a WPE build, or ``native`` to select native forces. The standard
build rejects explicit ``wpe``. Without a selection, a WPE build uses WPE for
compatible ordinary NEP batches and native for heterogeneous batches or qNEP.
Explicit ``wpe`` rejects batches with different cells, periodic boundaries,
atom counts or type order; use width 1 or ``native`` for mixed inputs. GPUMD
still computes the thermostat and SHC observers. ``fix`` applies only to its own stage; repeat it for every stage where atoms
should remain fixed. Its optional first argument selects a grouping method,
while ``heat_lan`` source and sink labels use method 0. Each case can have a
different number of atoms, groups and a different fixed wall. The temperature
columns in each case's ``compute.out`` are followed by the signed source and
sink energies in eV, using the ``system_to_bath`` convention. The shared
interface geometry configuration is read from the case directory when present,
otherwise from the working directory. Geometry and ``profile.out`` are written
per case. ``compute.out`` appends across stages. A temperature with zero
degrees of freedom is ``nan``. See :ref:`kw_interface_geometry` for the
configuration and profile columns. Use a fresh geometry prefix, profile output
and backup directory for each stage or run.

For local spectra, declare the same geometry before the diagnostic commands::

  interface_geometry geometry.in interface
  compute_interface_dos 1 2 4 33 1000 0 2 -1 local
  compute_interface_shc 2 2 4 33 1000 0.5 plane

These commands belong to a ``heat_lan`` stage and write per-case
``local_vacf.out``, ``local_vdos.out``, ``plane_plane_flux.out``,
``plane_shc_correlation.out``, ``plane_shc.out`` and
``plane_shc_blocks.out``. Use distinct prefixes and fresh output paths. The
DOS excludes fixed, moving and bath atoms; incomplete DOS blocks are dropped.
SHC retains sampled plane-flux rows from an incomplete block, but spectra use
complete blocks only. Sampling planes, angular frequency units, grid limits and
output columns are described in :ref:`kw_interface_geometry` and
:ref:`kw_compute_interface_shc`.

Each lane maintains its own GPU diagnostic buffers. The default text mode
reconstructs plane coefficients per lane. For grouped NEP sampling see
Compact NEMD output below. qNEP smooth and distributed SHC paths
are unsupported. GPU memory scales with lanes, selected atoms, correlation
history and planes; host output caches also grow with run length and complete
blocks. Choose batch width and sampling parameters accordingly. The GPU
regression can be run with
``python3 tests_regression/test_nemd_spectra_gpu.py /path/to/gpumd``.

To continue directly from each case's ``restart.xyz``::

  nvt_batch 2 . restart native
  potential nep.txt
  time_step 0.1
  fix 2
  ensemble heat_lan 300 100 10 0 1
  compute 0 1 2 temperature
  dump_restart 1000 backups_continue
  run 10000

Restart mode accepts directory input only, does not use a ``velocity`` command,
and requires a ``restart.xyz`` containing
velocities in every case; a missing restart or missing velocities is rejected.
Bath counters restart from zero, and the random-generator state is not saved;
the continuation is not an exact replay of an uninterrupted trajectory.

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

Compact NEMD output
-------------------

For each ``heat_lan`` stage, opt in immediately after the ensemble command and
before ``interface_geometry``::

  ensemble heat_lan 300 100 10 0 1
  nemd_output compact 10
  nemd_checkpoint 10000
  interface_geometry geometry.in interface
  compute_interface_profile 1 100 no profile.bin
  compute_interface_dos 1 2 4 33 1000 0 2 -1 local
  compute_interface_shc 2 2 4 33 1000 0.5 plane
  dump_restart 100000
  run 100000

The integer after ``compact`` sets the number of complete blocks per record. A final
record can contain fewer blocks. Weight merged correlations by their record
``count`` when combining unequal groups. This grouping does not guarantee
statistical independence. Incomplete correlation blocks are omitted; compact
SHC also omits per-sample plane-flux rows. The ordinary text output remains
the default. Compact DOS and SHC write
``<prefix>_vacf.bin`` and ``<prefix>_shc.bin``. The profile filename is the
one supplied to ``compute_interface_profile``; retain its geometry JSON and
bins file in the same relative locations. The compact profile stores
temperatures, not potential or kinetic energies. Each profile record contains
the end step, block times, sample count and bath counters. Compact DOS stores
C0 in float64, normalized tails and final spectrum in float32; SHC stores
correlations and final spectrum in float64. Profile temperatures use float32,
with time and bath metadata in float64. Compact temperature snapshots and
per-lane bath counters retain their requested sampling times. Dense output
stages up to 32 rows on the GPU; production runs with sparse output stage up
to 8 rows before transfer. Compact ``compute.out`` and ``thermo.out`` writes
are asynchronous, and the writer flushes queued dirty streams at intervals of
15 seconds. The writer applies backpressure at 256 MiB of queued data, except
that a single larger item may enter an empty queue; it computes checkpoint
FNV checksums in its worker thread. DOS work is grouped by its sampling schedule, and SHC block
correlations are merged on the GPU. Normal completion flushes pending rows;
interruption may lose them. Ordinary ``dump_restart`` is independent and
synchronous.

Eligible compact batch SHC for regular NEP compresses candidate centers and
reuses native large-box neighbor lists, network gradients and angular pair
derivatives. It accumulates correlations in four-sample FP64 tiles, including
the final partial tile. The full displacement guard still checks atoms outside
the compressed candidate set. Non-compact output, qNEP, NEP with ZBL and
other ineligible configurations retain the existing observer paths. For
heterogeneous batches, neighbor lists can rebuild selectively by lane while
checking the skin displacement for every lane at every step.

Read any compact file with ``tools/nemd_compact.py`` via ``read(path)``; its
``records`` expose block correlations and final spectra. ``read_profile`` in
``tools/interface_analysis.py`` accepts the compact profile and supplies NaN
for energies absent from it. Export the final mean spectrum to a new text file
(frequency in rad/ps is the first column)::

  python tools/nemd_compact.py local_vacf.bin mean_vdos.txt
  python tools/nemd_compact.py plane_shc.bin mean_shc.txt

Export refuses to overwrite an existing file. A spectrum without a final record
is readable as incomplete but cannot be exported; a truncated record is an
error.


Compact checkpoints
-------------------

``nemd_checkpoint 10000`` is optional and follows ``nemd_output`` in one
heat stage only. Each lane alternates ``nemd_slot0.bin`` and
``nemd_slot1.bin``. Steps are relative to that stage: select the newest valid
checkpoint for each lane, and require the same step across the batch. Restore
using the lane's original model template and a new output path::

  python tools/nemd_checkpoint.py case_0/nemd_slot0.bin case_0/model.xyz case_0/recovered.xyz

The command refuses to overwrite an existing XYZ. After checking the result,
use it as that lane's ``restart.xyz`` for the new segment. The reported bath
energies are diagnostics; RNG state and SHC correlation history are not
resumed. Slot replacement uses POSIX rename; it does not guarantee survival of
power loss. Ordinary ``dump_restart`` remains separately available.
