.. _kw_pimd_batch:

:attr:`pimd_batch`
==================

Run independent ring polymers on one GPU with a DeePMD model. This branch's
multi-trajectory driver does not support NEP; ordinary single-trajectory NEP
continues to use the regular input commands.
The first command selects the maximum number of simultaneous trajectories and
the input directory. Each immediate subdirectory containing ``model.xyz``
supplies one trajectory. A multi-frame XYZ input is also supported; its
output directories are ``<file>.frames/frame_000001``, etc.

::

  pimd_batch       8 cases
  potential        dp_settings.txt frozen_model.pt2
  dp_batch         on
  seed             12345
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
All structures use the same model, bead count, time step and temperature schedule. Each structure may have its own cell, atom count, atom ordering and
velocities. Missing velocities are initialized at the first ensemble temperature.
A fixed seed with the same ordered input list preserves the allocation of
random streams when changing batch width.
Within a ring the thermostat removes its total translational momentum with a
single velocity shift shared by all beads. Internal modes retain their relative
velocities. The ring propagates in continuous coordinates across periodic faces.

Force modes
-----------

For DeePMD, use ``potential <settings-file> <model.pt2>`` in a DeePMD-enabled
build. The first line of the settings file is ``dp <number of types> <symbols...>``
in model type-map order. ``dp_batch on`` (default) submits the independent
trajectory/bead graphs to the compact canonical GPU batch interface of the
custom DeePMD library. The exported PT2 model must support variable graph
sizes and return atomic energy, force and atomic virial, without extra frame,
atomic, or spin inputs. Different periodic images inside the cutoff are
separate edges. GPUMD reads the type-pair exclusions from the PT2 metadata.
Build with ``USE_DEEPMD`` and the accompanying DeePMD library that provides
the compact canonical graph batch interface and model metadata.
``dp_batch off`` evaluates frames separately. Depending on cell geometry it
uses GPUMD's minimum-image neighbor list, explicit periodic-image edges, or
the DeePMD fallback neighbor builder. Both modes feed the same GPUMD integrator
and output routines.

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

Each trajectory uses the target branch's ordinary PIMD integrator and its own
cell and random state. The updated cell of each ring is supplied to the next
force evaluation. SCR draws from a private barostat stream for each ring.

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
Each V4 checkpoint records the case name, segment, completed steps, time, bead
positions, velocities and forces, cell, random stream identity and states, model
fingerprints, effective run protocol and output sizes. Keep each case's
directory name when continuing in another parent directory. Older V2/V3
checkpoints with a stream identity can continue fixed-cell stages; continuation
in the middle of a pressure-controlled stage requires V4 bead forces. A V2
checkpoint has no case name, so keep it with its original case. All cases must
have distinct stream identities.
Random-state formats are implementation-specific: checkpoints from the donor
multi-trajectory implementation cannot continue their barostat random stream
in this branch. Use a checkpoint produced by this executable for continuation.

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
triclinic cell this distance is measured in Cartesian space. Nonzero winding
is rejected. Both restart forms resolve the
filename inside each case.
