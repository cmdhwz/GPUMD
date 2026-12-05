.. _kw_npt_batch:

:attr:`npt_batch`
=================

Run independent classical NPT trajectories on a single GPU. Put this command on
the first effective line of ``run.in``. For example, for four periodic
orthogonal cells at 300 K and a target pressure of 1 GPa::

  npt_batch 4 .
  potential qnep.txt
  kspace pppm 0.5
  time_step 0.5
  ensemble npt_scr 300 300 100 1 100 1000
  dump_thermo 500
  dump_xyz 2000 trajectory.xyz
  dump_restart 5000 restart_backups
  run 20000

Directory discovery, multi-frame XYZ input, output names and velocity
initialization follow :ref:`kw_nvt_batch`. Each trajectory has its own cell,
temperature, stress and pressure control. SCR uses independent thermostat and
barostat random streams for each input. To reproduce the streams for the same
ordered inputs, use ``velocity 300 seed 12345``. Velocities already present in
an input are retained. Successive ``ensemble`` / ``run`` segments continue the
cell, velocities and random streams. A restart XYZ restores the cell, positions,
masses and velocities. A new process starts a new stochastic stream unless a
seed is explicitly reused.

Use the ordinary :ref:`kw_ensemble` settings for ``npt_ber`` (Berendsen) or
``npt_scr`` (stochastic cell rescaling). Pressure and elastic modulus are in
GPa. Supply six pressure components for triclinic cells. The one-component
and six-component forms require full periodicity. qNEP requires full
periodicity in every lane.

The optional integer is the maximum batch width (default 128). In
``gpumd-wpe``, a group of two or more uses native GPUMD GPU force kernels to
handle independently changing lattices. This supports finite-cutoff NEP4
(including ZBL) and qNEP charge1/2 (including ZBL). Each charged trajectory
has its own charge constraint and electrostatic cell. PPPM updates the
reciprocal geometry with the lattice and batches FFTs for equal mesh dimensions.
A group containing one trajectory uses the WPE dynamic library, including a
one-trajectory tail. Use ``npt_batch 1 .`` to run all cases successively with
WPE. Standard ``gpumd`` uses native forces at both widths.
