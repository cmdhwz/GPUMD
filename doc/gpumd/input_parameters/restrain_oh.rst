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
