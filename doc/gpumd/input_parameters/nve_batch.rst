.. _kw_nve_batch:

:attr:`nve_batch`
=================

Run independent classical NVE trajectories in batches from XYZ restart
files. This must be the first effective command in ``run.in``::

  nve_batch 8 restart_backups 300
  potential nep.txt
  time_step 1
  ensemble nve
  compute_hac 10 1000 1
  run 100000

The arguments are the maximum batch size (1--65535), the backup directory,
the positive reference temperature in kelvin for HAC normalization, and an optional
backend (``wpe`` or ``native``). For qNEP charge1/charge2 trajectories,
including ZBL models, the default is ``native`` also in a WPE build. Otherwise a
WPE build defaults to ``wpe``; ordinary GPUMD defaults to ``native`` and rejects ``wpe``. Native batch supports NEP4
and qNEP charge1/charge2, including ZBL; charge3 requires WPE. WPE batches
are limited to 128 trajectories and larger requests are split.
All top-level regular files ending in ``.xyz`` are sorted by filename before
grouping. The last batch in each group may be smaller. ``restart_step_XXXXXXXXXX.xyz`` produces
``hac_step_XXXXXXXXXX.out``; other files produce ``hac_file_<stem>.out`` in the
working directory. Existing output files with the same names are overwritten.
If an output name exceeds 255 bytes, ``hac_index_<index>.out`` is used instead;
indices start at zero. The working directory's ``batch_diagnostics.out``
records the input-to-output mapping for each batch.

For qNEP charge1/charge2, restarts are automatically grouped by compatible atom
count, lattice, periodic boundaries and species order. Within each group,
velocities must be present and masses, charges and group labels are checked
against the group's reference. Other models require all restarts to have
identical atom count, species and order, masses, charges, groups, lattice and
periodic boundaries, with velocities present; the first file is the reference.
Only one each of ``potential``,
``ensemble nve``, ``compute_hac`` and ``run`` is required; a fixed ``time_step`` is optional and defaults to 1 fs;
``run`` must be last. One ``kspace`` command is also permitted for qNEP.
Use a temperature-independent NEP4 or qNEP model, optionally with ZBL.
An ordinary DeePMD-enabled GPUMD also accepts
``potential dp_settings.txt model.pt2`` and ``dp_batch on|off`` with the native
backend. See :ref:`kw_pimd_batch` for model requirements and force modes.
For qNEP, both Ewald and PPPM use independent electrostatics per trajectory.
Other commands and DFT-D3 are unsupported. WPE batch execution is experimental.
Explicit WPE multi-trajectory qNEP uses independent WPE instances per trajectory.
For multi-trajectory WPE batches, every real trajectory is checked against a fresh independent
single-cell WPE evaluation on force evaluations 1, 2, 11 and 101, and every
``GPUMD_WPE_BATCH_CHECK_INTERVAL`` evaluations thereafter (default 10000).
Set the environment variable to 0 to skip all reference evaluations.
Force, per-atom potential and atomic virial errors are compared in parallel on
the GPU. The working directory's ``batch_diagnostics.out`` records these
comparisons, initial center-of-mass velocities and per-trajectory energy
reports for all batches in the invocation. Each new invocation starts a new
diagnostics file. The main log shows batch and trajectory ranges, step
progress at approximately 10% intervals, and completion after the HAC files
have been written. On glibc systems, identical NEP4 summaries appear once
per invocation, including when WPE reference checks are enabled.
This mode uses one GPU. Within each batch the cell is shared, but interactions
and HAC are computed independently for each trajectory.
