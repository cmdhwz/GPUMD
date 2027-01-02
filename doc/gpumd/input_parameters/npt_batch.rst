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

Per-trajectory pressure schedules
---------------------------------

To set a different pressure range for each trajectory, add one line per case
between its stage's ``ensemble`` and ``run`` commands. The following example
uses four child directories named ``case_A`` through ``case_D``::

  npt_batch 4 .
  potential qnep.txt
  kspace pppm 0.5
  time_step 0.5
  ensemble npt_scr 300 300 100 0 100 1000
  npt_pressure case_A 0 10
  npt_pressure case_B 10 20
  npt_pressure case_C 30 15
  npt_pressure case_D 25 25
  dump_thermo 500
  run 20000

Use the exact child directory name, or ``frame_000001``, etc., for multi-frame
input. The two values are the starting and stopping target pressures in GPa.
Equal values hold a fixed target. Omitted cases use the pressures on the
``ensemble`` line. Each override applies to one ``run``. To continue holding
a case at its stopping pressure, specify that value for both ends in the
next stage. The coupling times, elastic moduli and thermostat settings are
shared. The pressure columns in ``thermo.out`` contain the measured pressures.

As in the PIMD ramp, update ``s`` in a stage of ``N`` steps uses
``P_start + (P_stop - P_start) * s / N``, with ``s = 0, ..., N-1``.
The stop value is the target at the boundary with the next stage.

For a three- or six-component barostat, a single pressure pair sets all normal
targets equally and all shear targets to zero. To control components separately,
write all starting components followed by all stopping components. The order
is ``xx yy zz`` or ``xx yy zz yz xz xy``, respectively. The same per-case
syntax applies to pressure-controlled :ref:`kw_pimd_batch` runs.

Mixed ensembles and temperature ramps
-------------------------------------

Both ``npt_batch`` and ``nvt_batch`` accept a sequence of classical NPT and
Langevin NVT segments in either order. Write the batch header once. Each
``ensemble`` selects the integrator for the following ``run``. NVT holds each
trajectory's current cell fixed. All segments keep its positions and velocities.

Use ``batch_temperature <case> <start_K> <stop_K>`` after the ensemble to
override that trajectory's target temperature for one run. Omitted cases
follow the ensemble temperatures. The temperature ramp uses the same step/N
fraction as the pressure ramp. For an input without velocities, a first-stage
override also supplies its initialization temperature. Input velocities are retained.
For example, in a batch containing a directory named ``case_A``::

  npt_batch 4 .
  potential nep.txt
  time_step 1
  ensemble npt_scr 300 300 100  10 10 10 0 0 0  50 50 50 50 50 50  1000
  batch_temperature case_A 300 350
  npt_pressure case_A 10 15
  run 100000
  ensemble nvt_lan 300 300 100
  batch_temperature case_A 350 300
  dump_thermo 500
  run 50000

If any stage changes the cell, the force backend is chosen for independently
changing lattices for the entire sequence.

Force backend
-------------

The optional integer is the maximum batch width (default 128). In
``gpumd-wpe``, a group of two or more uses native GPUMD GPU force kernels to
handle independently changing lattices. This supports finite-cutoff NEP4
(including ZBL) and qNEP charge1/2 (including ZBL). Each charged trajectory
has its own charge constraint and electrostatic cell. PPPM updates the
reciprocal geometry with the lattice and batches FFTs for equal mesh dimensions.
A group containing one trajectory uses the WPE dynamic library, including a
one-trajectory tail. Use ``npt_batch 1 .`` to run all cases successively with
WPE. Standard ``gpumd`` uses native forces at both widths.

Proton hopping
--------------

For a classical NPT or NVT batch segment, add for example::

  compute_proton_hopping 50 1.30 0.10 100

The parameters are the sampling interval in steps, maximum O--H distance
(angstrom), minimum difference between the two nearest O distances (angstrom),
and residence time (fs). The time step must be fixed and positive. Each lane
must contain at least one H and two O atoms; other species are ignored. The
initial positions and then every interval after integration are sampled with
the current lane cell and periodic boundaries. A valid nearest O must remain
unchanged for the residence time, including the initial assignment. Invalid
samples interrupt the candidate without erasing its confirmed assignment.
Changes between confirmed assignments, including returns, are counted.

Each lane appends a segment to ``proton_hopping.out`` with segment-relative
time in ps, cumulative hops, distinct H atoms that hopped, and hops per H per
ps. Rows are written about once per ps and at the last sample.
``proton_events.out`` records onset and confirmation times in ps and the H,
previous O and new O IDs (one-based row numbers in that lane's XYZ input).
State resets at every run. Both files contain a comment marking each segment.

Add ``detail`` to write ``proton_initial.out`` and ``proton_segments.out``;
add ``detail geometry`` to also write ``proton_geometry.out``. Segment rows
cover each H's consecutive candidates on the actual sampling grid, including
invalid candidates (O ID 0); endpoints are inclusive MD steps. Initial rows
record the first confirmed assignment. Geometry records onset and confirmation
for each confirmed hop, using that lane's cell at each sample, including the
O--O minimum-image vector, O--H distances and nearest Na and Cl IDs and
distances (absent species: ID 0, distance -1). IDs are lane-local and one-based.

The whitespace-separated columns are::

  proton_initial.out:  H_ID first_O first_onset_step first_confirm_step
  proton_segments.out: H_ID candidate_O first_step last_step
  proton_geometry.out: onset_step confirm_step H_ID from_O to_O phase dx_A dy_A dz_A rOH_from_A rOH_to_A Na_from_ID rNa_from_A Cl_from_ID rCl_from_A Na_to_ID rNa_to_A Cl_to_ID rCl_to_A

An H never confirmed has ``first_O=0`` and both first-step fields ``-1``.
Each H's candidate segments cover all sampled steps from zero to the final
sample, without gaps or overlaps, with adjacent equal candidates merged.
Both endpoints are inclusive: the number of samples is
``(last_step-first_step)/interval_steps + 1``. The confirmation threshold is
``dwell_steps = max(0, ceil(dwell_fs/(dt_fs*interval_steps) - 1e-9)) * interval_steps``.
A valid candidate is confirmed at its first step plus ``dwell_steps`` if it
remains valid through that sample. Invalid candidates break the dwell timer but
do not clear the prior confirmed assignment.

Each confirmed hop has two geometry rows: ``phase=0`` is the candidate onset
and ``phase=1`` its confirmation. The vector points from the old O to the new O
under the minimum-image convention; distances and coordinates are in angstrom.
No nearest ion of a given species is represented by ID 0 and distance -1. When
the dwell is zero the two rows describe the same sample.

Detailed segment headers give schema, sampling parameters and ``segment_id``,
the byte offset of the corresponding header in ``proton_events.out``. Normal
completion writes an end marker and the last actual sample step; a missing end
marker indicates an incomplete segment. To validate the records, run::

  python scripts/replay_proton_hopping.py case_A/proton_segments.out
  python scripts/replay_proton_hopping.py case_A/proton_segments.out --dwell-fs 10

Add ``--dwell-fs FLOAT`` to print a replay with a different residence time.
The candidate records cannot recover denser sampling or different geometric
thresholds; geometry is available only for events confirmed in the original run.
This command also works in ordinary classical runs and standalone ``nve_batch``;
native single-direction ``hnemd_batch`` is also supported; PIMD is unsupported.

Fixed-cell native NVT batches reuse the NEP or qNEP radial neighbor list when
its cutoff covers the requested distance thresholds. NPT, WPE and cases where
that coverage cannot be established search the lane's oxygen atoms directly.
