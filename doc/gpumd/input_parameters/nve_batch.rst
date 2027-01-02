.. _kw_nve_batch:

:attr:`nve_batch`
=================

Run independent classical NVE trajectories in batches from XYZ restart
files. This must be the first effective command in ``run.in``::

  nve_batch 8 restart_backups 300
  potential nep.txt
  time_step 1
  ensemble nve
  dump_thermo 500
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

Both backends support ``dump_thermo <interval>`` once, with a positive
integer step interval. Each trajectory writes the standard 18 columns at
multiples of the interval, independently of HAC sampling. The temperature
is measured from the trajectory velocities, not the HAC reference temperature.
Files use the HAC suffix with the prefix ``thermo``, e.g.
``thermo_step_0000000001.out``, ``thermo_file_sample.out`` or
``thermo_index_0.out``. These files are overwritten on a new invocation.
Thermo can be the only measurement.

For qNEP charge1/charge2 and native NEP4, restarts are automatically grouped by compatible atom
count, lattice, periodic boundaries and species order. Within each group,
velocities must be present and masses, charges and group labels are checked
against the group's reference. Other models require all restarts to have
identical atom count, species and order, masses, charges, groups, lattice and
periodic boundaries, with velocities present; the first file is the reference.
One each of ``potential``, ``ensemble nve`` and ``run`` is required, along with
at least one of ``dump_thermo``, ``compute_hac``, ``compute_proton_hopping`` or an active
:ref:`restrain_oh <kw_restrain_oh>` wall (at most one of each). A wall alone is
allowed, including when its logging interval is zero.
To apply the O-H barrier to selected trajectories, append ``only`` and
restart stems to ``restrain_oh``, e.g.
``restrain_oh O H barrier 0.05 0.08 1000 only restart_step_0000005000 sample_b``.
Both backends match stems before grouping. The diagnostics record wall
selection and log paths. Average HAC separately for each bias condition.
``hac_terms`` requires ``compute_hac``. A fixed positive ``time_step`` is optional and defaults to 1 fs;
``run`` must be last. One ``kspace`` command is also permitted for qNEP.
Use a temperature-independent NEP4 or qNEP model, optionally with ZBL.
An ordinary DeePMD-enabled GPUMD also accepts
``potential dp_settings.txt model.pt2`` and ``dp_batch on|off`` with the native
backend. See :ref:`kw_pimd_batch` for model requirements and force modes.
For qNEP, both Ewald and PPPM use independent electrostatics per trajectory.
For example, ``compute_proton_hopping 50 1.15 0.10 100 detail geometry``
writes the files described in :ref:`kw_npt_batch`. Their suffix is the same as
the HAC output after removing ``hac``: for example, ``hac_step_0000000001.out``
maps to ``proton_events_step_0000000001.out`` and similarly for the other proton
files. Proton files append segments; HAC files are overwritten. Longer prefixes
are considered when choosing an index fallback for long input names.
Other commands and DFT-D3 are unsupported. WPE batch execution is experimental.
Explicit WPE multi-trajectory qNEP and NEP4-ZBL use independent WPE instances per trajectory.
For plain ``nep4_charge1`` and ``nep4_charge2``, setting
``GPUMD_WPE_QNEP_QUEUE=1`` opts into a shared same-cell WPE force queue.
This requires a WPE library supporting qNEP queues; older builds without that
support reject them. Odd trajectory counts use one padding lane with no trajectory output.
For multi-trajectory WPE batches, every real trajectory is checked against a fresh independent
single-cell WPE evaluation on force evaluations 1, 2, 11 and 101, and every
``GPUMD_WPE_BATCH_CHECK_INTERVAL`` evaluations thereafter (default 10000).
Set the environment variable to 0 to skip all reference evaluations.
Force, per-atom potential and atomic virial errors are compared in parallel on
the GPU. The working directory's ``batch_diagnostics.out`` records these
comparisons, initial center-of-mass velocities and per-trajectory energy
reports for all batches in the invocation. Each new invocation starts a new
diagnostics file. The main log shows batch and trajectory ranges, step
progress at approximately 10% intervals, and completion after the requested
measurements have finished. On glibc systems, identical NEP4 summaries appear once
per invocation, including when WPE reference checks are enabled.
This mode uses one GPU. Within each batch the cell is shared, but interactions
and HAC are computed independently for each trajectory.
