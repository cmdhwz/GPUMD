.. _kw_restrain_oh:

:attr:`restrain_oh`
===================

Add a conservative one-sided O--H flat-bottom wall to classical dynamics::

  restrain_oh O H 1.15 15625 4 1000 1.25

The syntax is ``restrain_oh O_symbol H_symbol r0 k [power] [log_interval] [r_init_max]``.
Distances are in angstrom and ``k`` is in eV/angstrom**power. The default
power is 2 (allowed: 2, 3, 4), log interval is 1000 steps, and the maximum
initial O--H distance is 1.25 angstrom. A zero log interval disables logging.
``restrain_oh off`` or ``k <= 0`` disables the wall.

On first activation each H is bound to its unique nearest O within
``r_init_max`` under periodic minimum-image distances. A missing or tied host
is an error. The binding stays fixed through later runs, parameter changes and
HNEMD warmup-to-driven handoff in the same invocation, including while the
wall is off. A new invocation or restart constructs a new binding from its
starting geometry; the host table is not saved in a restart file. MC type
swapping is unsupported after binding, and active PIMD is unsupported.

For each fixed pair, the wall contributes zero for ``r <= r0`` and
``U = k/power * (r-r0)**power`` otherwise. The force is finite: this is a
soft wall and does not guarantee zero hopping or a maximum distance. It can
alter the dynamics and requires system-specific validation. The example is a
smooth quartic wall giving 0.16 eV at 1.23 angstrom; its parameters are an
illustration, not physically validated coefficients. Wall potential energy is
already included in the reported potential energy; do not add it again.

Each log segment reports ``step num_hits hit_fraction max_rOH_A U_wall_eV
F_wall_rms_eV_A`` at the requested interval. The maximum is sampled only on
log steps, so use interval 1 to inspect every step when necessary. Ordinary
runs append ``oh_wall.out``; structure batches append it in each case
directory. Standalone ``nve_batch`` uses the HAC suffix, for example
``oh_wall_step_0000000001.out``. HNEMD driven lanes use, for example,
``oh_wall_x.out`` or ``case_A/oh_wall_x.out``; a warmup logs separately in its
ordinary or case directory.

Smooth proton-transfer barrier
------------------------------

To raise the energy of shared protons without binding H to an initial O, use::

  restrain_oh O H barrier 0.05 0.08 1000

Arguments after ``barrier`` are the height in eV per local O-H-O triplet,
the positive Gaussian width in angstrom and an optional log interval
(default 1000, zero disables logging). Zero height disables the bias.
For each H the GPU sums over all unordered pairs of nearby oxygens using
minimum-image O-H distances a and b. Each pair contributes
``height * exp(-0.5*((a-b)/width)**2) * S(a) * S(b)``.
S is one up to 1.4 angstrom and zero from 1.7 angstrom. In between,
``S = x**3 * (10 - 15*x + 6*x**2)`` with ``x = (1.7-r)/0.3``.
The bias is symmetric under oxygen exchange and can change equilibrium
vibrations. The height applies to one pair at equal distances inside
the fully weighted region. It is not a measured free-energy barrier.

The site energy belongs to H, with the corresponding site-energy virial
on the two O neighbours. The barrier log columns are step, local pair
count, pairs per H, maximum pair energy, total bias energy (eV), and
the RMS norm of the two radial energy derivatives (eV/angstrom).

Fixed-pair barrier
------------------

For fixed ice topology, the optional fixed-pair form is::

  restrain_oh O H barrier_fixed 0.10 0.08 1000

It uses the same height, width, log interval, symmetric pair energy and
1.4--1.7 angstrom switching function as the dynamic barrier. At configuration,
each H selects its two nearest O atoms by minimum-image distance, even
when either is beyond 1.7 angstrom. Those atom pairs remain fixed across
NVT-to-NVE stages and HNEMD warmup-to-driven cloning; a third O moving
closer does not replace either one. Ordinary barrier remains dynamic
and sums over all nearby O pairs.

A new invocation using a restart binds new pairs from the restart geometry.
Use this mode only for fixed ice topology and validate its effect on the
dynamics. Proton hopping measurement is unchanged and can diagnose events
that leave the selected O pair.

EMD and batch selection
-----------------------

For a single classical EMD trajectory, use the same bias during
equilibration and NVE sampling. It persists across runs until changed::

  potential nep.txt
  kspace pppm 0.5
  time_step 0.2
  restrain_oh O H barrier 0.05 0.08 1000
  ensemble nvt_lan 300 300 100
  run 100000
  ensemble nve
  dump_thermo 500
  compute_hac 5 20000 10
  run 200000

For a standalone restart batch, specify the bias again in the new input.
Select trajectories by exact restart filename without the final ``.xyz``::

  nve_batch 50 restart_backups 300 native
  potential nep.txt
  kspace pppm 0.5
  time_step 0.2
  ensemble nve
  restrain_oh O H barrier 0.05 0.08 1000 only restart_step_0000005000 sample_b
  dump_thermo 500
  compute_hac 5 20000 10
  run 200000

This selects ``restart_step_0000005000.xyz`` and ``sample_b.xyz`` across
all batches. Omit ``only`` and its list to bias every trajectory. For
``nvt_batch`` followed by NVE, select case directory names instead.
The bias contributes to the forces, potential energy and virials used
for transport. Separate biased and unbiased trajectories when averaging HAC.

HNEMD batch selection
---------------------

Append ``only`` and one or more case names to either form of the command::

  restrain_oh O H barrier 0.05 0.08 1000 only 01_pure_z 02_random_z

The fixed-pair form accepts the same selection, for example::

  restrain_oh O H barrier_fixed 0.10 0.08 1000 only 01_pure_z 02_random_z

Omit the suffix for the whole batch. In multi-structure runs, place the
command after the warmup run for driven dynamics alone, or before warmup
to carry it into production. A later command replaces the selection.
Case names are directory basenames, or restart stems for replicas.
Three-direction cases apply the same selection to all their directions.
With a single ``hnemd_batch current`` or ``hnemd_batch restart.xyz`` command,
select driven axes instead, e.g. ``only x z``. Unselected lanes receive no
bias and do not write wall logs.
