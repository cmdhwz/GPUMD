.. _kw_pimd_batch:

:attr:`pimd_batch`
==================

Run independent ring polymers on one GPU with GPUMD or GPUMD-WPE and a NEP4, qNEP1/2 or DeePMD model.
The first command selects the maximum number of simultaneous trajectories and
the input directory. Each immediate subdirectory containing ``model.xyz``
supplies one trajectory. A multi-frame XYZ input is also supported; its
output directories are ``<file>.frames/frame_000001``, etc.

::

  pimd_batch       8 cases
  potential        dp_settings.txt frozen_model.pt2
  dp_batch         on
  seed             12345
  pimd_beads       ice_high 32
  time_step        0.5
  ensemble         pimd_scr 16 300 300 100 0 5 100 1000
  npt_pressure     ice_low 0 2
  npt_pressure     ice_high 8 4
  dump_thermo      200
  dump_xyz         2000 trajectory.xyz velocity
  dump_beads       2000 1 0
  dump_pimd_restart 5000 restart_backups
  run              100000

This example uses stochastic cell rescaling. The structure in
``cases/ice_low/model.xyz`` ramps from 0 to 2 GPa and the one in
``cases/ice_high/model.xyz`` ramps from 8 to 4 GPa. Other cases follow the
0 to 5 GPa default. Each ring has one physical cell shared by its own beads.
All structures use the same model, time step and temperature schedule. The
ensemble bead count is the default. ``pimd_beads <case> <count>`` overrides it
for that case in every segment. Specify each override once before the first
``run``; the count must be even and between 2 and 128. Different bead counts
run simultaneously in the same group. Each structure may have its own cell, atom count, atom ordering and
velocities. Missing velocities are initialized at the first ensemble temperature.
A fixed seed with the same ordered input list preserves the allocation of
random streams when changing batch width.
Within a ring the thermostat removes its total translational momentum with a
single velocity shift shared by all beads. Internal modes retain their relative
velocities. The ring propagates in continuous coordinates across periodic faces.

Force modes
-----------

In a WPE-enabled build, NEP4 and NEP4-ZBL use a separate WPE PIMD queue
for each trajectory. GPUMD retains the SCR integrator and WPE supplies only
the force evaluation. If any ring is nonperiodic, has a cell thickness less
than three times the cutoff, or uses eco, the whole group falls back to native
NEP and reports this in the log. A changing cell is rechecked during NPT;
once selected, the native fallback remains active for the group. DeePMD
continues to use its existing backend.

For finite-cutoff ``nep4`` or ``nep4_zbl``, use only
``potential <nep-file>``. The native neighbor and force kernels take a separate
frame for each trajectory/bead pair. Each frame uses its parent ring's current
cell for periodic images. During a pressure run GPUMD refreshes the host cell
geometry before the next native neighbor calculation.

For plain ``nep4_charge1`` and ``nep4_charge2``, use ``potential <nep-file>``
and optionally ``kspace ewald`` or ``kspace pppm [spacing]``. The native
packed qNEP backend is the default even in a WPE build. Each bead uses its
own cell and electrostatics, including during pressure-controlled runs.
Optionally, ``pimd_force_batch <frames>`` limits the
number of bead frames evaluated at once by native qNEP1/2. It requires fixed,
identical cells and atom types within each group. All frames are evaluated
before the second integration step. The default evaluates the entire group.
Predicted charge and BEC output in ``dump_xyz`` is unavailable in this mode.
The kspace command must also match when continuing a checkpoint.

In a WPE build, ``pimd_batch <width> <source> wpe`` explicitly selects the
experimental shared qNEP queue. Each group requires identical atom types and
ordering and identical, fully periodic orthogonal fixed cells; eco and
pressure control are unsupported. Up to 128 bead frames are submitted per
group; larger requests are split into waves. Different bead counts are allowed.
The opt-in and kspace settings are part of the continuation protocol. The
shared queue requires a WPE library built with qNEP queue support.
For older libraries or heterogeneous cells, omit ``wpe`` to use native qNEP.

For DeePMD, use ``potential <settings-file> <model.pt2>`` in a DeePMD-enabled
build. The first line of the settings file is ``dp <number of types> <symbols...>``
in model type-map order. ``dp_batch on`` (default) submits the independent
trajectory/bead graphs to the compact canonical GPU batch interface of the
custom DeePMD library. The exported PT2 model must support variable graph
sizes and return atomic energy, force and atomic virial, without extra frame,
atomic, or spin inputs. Different periodic images inside the cutoff are
separate edges. GPUMD reads the type-pair exclusions from the PT2 metadata.
Enable ``GPUMD_DP_CANONICAL=1`` alongside the normal ``USE_DEEPMD`` configuration
of the makefile; the metadata reader uses libarchive and json-c.
``dp_batch off`` evaluates each frame separately using DeePMD's own neighbor
builder. Both modes feed the same GPUMD integrator and output routines.

Controls, files and continuation
--------------------------------

For orthogonal cells, both ``ensemble pimd`` and ``ensemble pimd_scr`` accept
isotropic ``P_start P_stop C tau_p`` and the directional form
``Px0 Py0 Pz0 Px1 Py1 Pz1 Cx Cy Cz tau_p`` after the temperature controls.
Fully periodic cells, including triclinic ones, also accept six starting
pressures, six stopping pressures, six moduli, then ``tau_p``. Each group of
six follows ``xx yy zz yz xz xy`` order. For example, this ramps only the
target xy shear stress from 0 to 1 GPa::

  ensemble pimd_scr 16 300 300 100  0 0 0 0 0 0  0 0 0 0 0 1  100 100 100 50 50 50 1000

Pressures and moduli are in GPa. The target at zero-based step *i* is
``start + (stop - start) * i / run_steps``. A subsequent segment can start at
the previous stop. Repeat ``ensemble``, the desired dump commands and ``run``
for each segment. Time step carries forward. Ring positions, velocities, cells
and lane random streams carry forward between segments.
Between ``ensemble`` and ``run``, use
``npt_pressure <case> <P_start> <P_stop>`` to override the pressure for one
ring in that segment. Use the exact child directory name (one token), or
``frame_000001``, etc., for multi-frame input. Equal endpoints hold a fixed
pressure. A single pair on a directional barostat sets all three normal
pressures equally and the shear targets to zero. For individual components,
supply all starting values followed by all stopping values in the same order
as ``ensemble``. A case without an override uses the segment's ensemble targets.
Repeat the override for each segment that needs it.

For fixed-cell ``ensemble pimd``, put ``batch_temperature <case> <T_start> <T_stop>``
between ``ensemble`` and ``run`` to override one case's temperature ramp in
that segment. Temperatures must be positive finite values in K. Other cases use
the ensemble temperatures; repeat the command for each segment that needs it.
The case name follows the same rules as ``npt_pressure``. The override also
sets the initial velocity temperature when velocities are generated. Existing
velocities and restart phase space are retained. This command is unavailable
for pressure-controlled ensembles and ``pimd_scr``.
At each pressure step GPU kernels
reduce the stress of each ring, update its own cell and displace each bead
by the same change to that atom's centroid. Both force backends use the updated
cell of each bead's parent ring. SCR draws from a private barostat
stream for each ring.

Repeated identical dump_thermo commands within a segment take effect once.
Different intervals in the same segment are an error.

Each case receives its own files. ``thermo.out`` uses the ordinary PIMD columns
(target temperature, quantum kinetic-energy estimate, potential energy, six
stress components and lattice). ``dump_xyz`` writes the centroid trajectory.
``dump_beads`` writes each bead to ``beads_dump_<index>.xyz``. These trajectory
and thermo files append. ``dump_pimd_restart`` replaces ``restart_beads.xyz``
and optionally saves cumulative-step copies under its case's backup directory.

To resume the same protocol mid-ramp, add
``read_pimd_restart restart_beads.xyz continue`` before the first run and keep
the original segment lengths, effective pressure targets for that case,
ensemble parameters, model and time steps through the saved stage.
Each V3 checkpoint records the case name, segment, completed steps, time, bead
positions and velocities, cell, random stream identity and states, model
fingerprints, effective run protocol and output sizes. Keep each case's
directory name when continuing in another parent directory. A V2 checkpoint
with a stream identity can also continue. It has no case name, so keep it
with its original case. All cases must have distinct stream identities.

Cases can resume from different steps or segments in one invocation. After
``k`` completed steps of a segment of length ``N``, the next pressure update
uses that case's ramp at ``k / N``. A checkpoint with ``k = N`` starts the next
segment at step zero. Use the same executable and CUDA random-state implementation.
To roll back, restore the case outputs to their checkpoint sizes or resume
in case directories with no trajectory or thermo output files.

To begin a new pressure schedule from saved bead configurations, use
``read_pimd_restart restart_beads.xyz``. This also accepts the original branch's
centroid-plus-beads restart files. It allocates fresh streams from the run seed
and case ordering. Older wrapped coordinates are reconstructed once in adjacent
bead order, assuming each physical link used its shortest periodic image. For a
triclinic cell this distance is measured in Cartesian space. Tied shortest
images and nonzero winding are rejected. Both restart forms resolve the
filename inside each case.
