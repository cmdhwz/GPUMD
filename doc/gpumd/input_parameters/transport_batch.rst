.. _kw_transport_batch:

Classical DeePMD transport batches
=================================

These commands run independent fixed-cell trajectories on one GPU. They require
a DeePMD build and ``potential <DP settings> <model>``. The batched backend is
on by default and requires a compatible GPU canonical-graph model without
long-range, spin, frame or atomic parameters, or a halo requirement. An
unsupported request fails; it does not silently switch backend. ``dp_batch off``
selects the per-frame reference path for comparisons.

NVE and HAC
-----------

For example::

  nve_batch 4 restarts 300 native
  potential dp_settings.txt frozen_model.pt2
  time_step 0.5
  ensemble nve
  compute_hac 10 1000 1
  run 100000

The first command supplies the maximum number of simultaneous trajectories,
restart directory, and HAC reference temperature in kelvin. The final
``native`` is optional. Every regular ``.xyz`` restart in the directory must
contain velocities; all restarts must have the same atom count, species,
masses, charges, group labels, cell and periodicity. The files are processed in
sorted order, with numbered ``restart_step_*.xyz`` files sorted numerically.
``restart_step_0000000001.xyz`` produces ``hac_step_0000000001.out``; other
names produce ``hac_file_<name>.out``. The final wave can be smaller than the
requested width. ``batch_diagnostics.out`` reports each lane's initial center
of mass velocity and NVE energy drift.

For each trajectory HAC uses the virial-velocity heat current, excluding
convective terms. The reference temperature is used only to normalize the
running thermal conductivity (RTC). It does not control the NVE temperature.
Each output has the same 11 columns as ``hac.out``. The time is the mean lag
of each output window, including a final incomplete window. Nonzero optional
``compute_hac`` flags are unsupported in this batch mode.

Add ``hac_terms on`` before ``run`` to write an additional file for each
trajectory, named like its HAC file with the prefix ``hac_terms_``. The default
is ``off``. This command is available only for ``nve_batch``::

  hac_terms on

The file contains correlations of kinetic convective current K, potential
convective current U, and virial current W. No mean or convective contribution
is subtracted. Its header states the reference temperature, volume, sample
interval and columns. The 19 columns are time in ps followed by x, y, z for
each of KK, UU, WW, KU, KW and UW, in that order. Cross terms sum both time
orderings; all correlations divide by the number of available time origins.
The ``Nc`` unwindowed rows give lags 0 through ``Nc-1``, independent of the
HAC output interval. Correlations use squared GPUMD internal current units,
``(eV Angstrom / 10.18051 fs)^2``. The file does not contain RTC.
In CUDA DeePMD builds, double-precision FFT correlation is attempted when
``Nc >= 4096`` and ``sampled_frames * Nc * batch_width >= 2e9``. If its
workspace or plans cannot be allocated, calculation falls back to direct
correlation. Other cases use direct correlation.

The separate optional command ``dp_dual_graph on`` enables cached DeePMD
energy-and-force and atomic-virial graphs for ``nve_batch``. It defaults to ``off``
and requires ``dp_batch on``. With a HAC sampling interval greater than one,
atomic virials are requested only on sampling steps. An unsupported DeePMD
library prints a warning and retains the existing every-step virial path. At
interval one the existing path is used. Explicit ``on`` reports the selected
path and call counts for each wave. This requires a compatible newer DeePMD
backend and uses additional GPU memory for the second graph.

The optional ``batch_diagnostics_interval <nonnegative integer>`` command may
appear once in the production block, before ``run``. If omitted, NVE reports
energy at step 0 and at up to 10 progress milestones per wave. For example,
``batch_diagnostics_interval 1000`` selects an interval of 1000 steps. A
positive value reports step 0 and every exact multiple of that interval,
counting integration steps from 1 separately for each wave. Zero disables
diagnostics entirely and does not open or modify an existing
``batch_diagnostics.out``. When enabled,
all waves contribute to the same file. HNEMD reports only initial center of
mass velocities, with no periodic energy reports, regardless of the positive
interval. The filename is fixed.

HNEMD
-----

A restart can be used directly::

  hnemd_batch restart.xyz native
  potential dp_settings.txt frozen_model.pt2
  time_step 0.5
  ensemble nvt_nhc 300 300 100
  compute_hnemd 1000 0.00001 0 0
  compute_shc 2 250 0 1000 400.0
  run 100000

Alternatively, run one ordinary field-free NVT warmup before the batch. The
potential and time step are inherited by the production run::

  potential dp_settings.txt frozen_model.pt2
  time_step 0.5
  ensemble nvt_nhc 300 300 100
  run 10000
  hnemd_batch current
  ensemble nvt_nhc 300 300 100
  compute_hnemd 1000 0.00001 0 0
  run 100000

The warmup starts from ``model.xyz``. Its final positions and velocities are
cloned into three independent trajectories, driven along positive x, y and z.
Production requires a constant-temperature ``nvt_nhc`` ensemble and a positive
x field in the command; optional ``compute_shc`` uses direction 0 and records
each driven direction. Results are appended to ``kappa_x.out``, ``kappa_y.out``,
``kappa_z.out`` and, if requested, ``shc_x.out``, ``shc_y.out``, ``shc_z.out``.
The production command set is intentionally limited to the commands shown,
plus ``dp_batch on|off`` and ``batch_diagnostics_interval``. WPE, NEP and other
force models are not supported by these batch drivers. Ordinary GPUMD runs
retain their existing behavior.

NVT
---

``nvt_batch`` runs independent fixed-cell DeePMD Langevin trajectories in
GPU batches::

  nvt_batch 128 structures.xyz
  potential dp_settings.txt frozen_model.pt2
  velocity 300 seed 12345
  time_step 0.5
  ensemble nvt_lan 300 300 100
  dump_thermo 100
  dump_xyz 1000 trajectory.xyz velocity force potential
  dump_restart 10000
  run 10000

The optional width defaults to 128. The source is a multiframe extended XYZ
or a directory whose direct children contain ``model.xyz``. Multiframe output
is written to ``structures.xyz.frames/frame_000001/`` and subsequent frame
directories; directory inputs write into their respective child directories.
Cells, atom counts, and species order may differ. Existing input velocities
are preserved; missing velocities use ``velocity`` (default 300 K). The
optional seed initializes both velocities and thermostat streams. Restart files
save coordinates and velocities but not random-generator state, so restarting
does not reproduce an uninterrupted trajectory step by step.

This driver accepts one or more fixed-cell ``run`` segments, each using an
``nvt_lan`` ensemble (subsequent segments inherit ``time_step`` and
``ensemble`` from the previous segment unless overridden) and its own optional
``dump_thermo``, ``dump_xyz``, and ``dump_restart <interval> [backup_dir]``
commands. XYZ output and restart backup directories require plain single-level
names; charge, BEC, unwrapped positions, and wildcard filenames are
unsupported. ``dp_batch off`` selects the per-frame DeePMD
reference backend using the same integrator. Ordinary non-batch NVT runs are
unchanged.
