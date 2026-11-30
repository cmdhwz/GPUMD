.. _kw_nve_batch:

:attr:`nve_batch`
=================

Run independent classical NVE trajectories in batches from numbered restart
backups. This must be the first effective command in ``run.in``::

  nve_batch 8 restart_backups 300
  potential nep.txt
  time_step 1
  ensemble nve
  compute_hac 10 1000 1
  run 100000

The arguments are the maximum batch size (1--65535), the backup directory,
and the positive reference temperature in kelvin for HAC normalization.
Files named ``restart_step_<step>.xyz`` are sorted by numeric step; the final
batch may be smaller. Each trajectory produces ``hac_step_<step>.out`` in the
working directory; existing files with the same names are overwritten.

All restarts must contain velocities and have identical atom count, species and
order, masses, charges, groups, lattice and periodic boundaries. The first
numbered restart is the reference. Only one each of ``potential``,
``ensemble nve``, ``compute_hac`` and ``run`` is required; a fixed ``time_step`` is optional and defaults to 1 fs;
``run`` must be last. One ``kspace`` command is also permitted for qNEP.
Use a temperature-independent NEP4 or qNEP model, optionally with ZBL.
For qNEP, both Ewald and PPPM use independent electrostatics per trajectory.
Other commands, WPE and DFT-D3 are unsupported. This mode uses one GPU. The cell is
shared but interactions and HAC are computed independently for each trajectory.
