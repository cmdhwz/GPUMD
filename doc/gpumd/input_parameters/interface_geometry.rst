.. _kw_interface_geometry:

.. index::
   single: interface_geometry (keyword in run.in)
   single: compute_interface_profile (keyword in run.in)
   single: compute_interface_dos (keyword in run.in)
   single: compute_interface_shc (keyword in run.in)
   single: dump_interface_atoms (keyword in run.in)

Shared interface geometry, profile, local VDOS, and atom snapshots
==================================================================

These opt-in commands use one fixed atom-to-bin mapping for local profile, velocity-autocorrelation, and selected atom snapshot outputs. They do not change :ref:`compute_chunk <kw_compute_chunk>` dynamic binning or :ref:`compute_dos <kw_compute_dos>`.

Syntax
------

Declare the geometry before each dependent command::

  interface_geometry <config_file> <output_prefix>
  compute_interface_profile <sample_steps> <samples_per_block> <remove_bin_drift> <output_file>
  compute_interface_dos <sample_interval> <Nc> <block_samples> <num_omega> <max_omega_rad_ps> <bin_lo> <bin_hi> <type_id|-1> <prefix>
  dump_interface_atoms <sample_steps> <samples_per_block> <bin_lo> <bin_hi> <prefix>

One ``interface_geometry`` declaration is allowed per run. The shared geometry is initialized in ``Measure::pre_run`` after that run's integration initialization. Its mappings are released after all actions finish; declare it again for a later run. Geometry and interface output paths must be distinct and must not already exist. Files and headers are created only in ``post_run`` using exclusive creation; interruption before ``post_run`` leaves no interface output files.

Configuration file
------------------

The configuration is whitespace-delimited text. Blank lines and text after ``#`` are ignored. Each key must appear once, except ``sampling_planes`` and ``bin_group`` are optional::

  axis z
  bin_width_A 5.0
  interfaces 2 3.0 7.0
  sampling_planes 2 2.0 8.0
  material_group 1
  bath_groups 0 0 1
  bin_group 2

* ``axis`` selects the binning coordinate.
* ``bin_width_A`` is finite and positive. Bins start at zero; the final bin may be shorter.
* ``interfaces`` is the required physical material-boundary list. It gives a count followed by that many finite coordinates; use zero when the reference geometry has no material boundary. Periodic-axis coordinates are wrapped into ``[0,L)`` at pre-run and sorted; duplicates after wrapping are rejected. Nonperiodic-axis coordinates must already lie in ``[0,L)``. These coordinates alone set the M1 ``interface_crossing`` bin flag. A plane exactly on a bin edge does not mark either adjacent bin as crossing it.
* Optional ``sampling_planes`` gives the independent plane list for ``compute_interface_shc``. It uses the same count, PBC normalization, sorting, range, and uniqueness rules as ``interfaces``. If omitted, the normalized ``interfaces`` list is used, preserving existing configurations and plane IDs. An explicit ``sampling_planes 0`` is valid for geometry/profile use; SHC rejects an empty sampling list. SHC ``plane_id`` is the zero-based index in the sorted ``sampling_planes_A`` JSON array, even when its coordinates differ from the physical interfaces.
* ``material_group method`` takes material IDs from the indicated ``model.xyz`` group-label column. It never infers material identity from position. Every atom, including bath atoms, retains this material ID. A bin with multiple material IDs, or no atoms, has ``material_id=-1``.
* ``bath_groups method source_id sink_id`` explicitly identifies source and sink labels. They must be distinct IDs in the selected method. Bath membership is stored independently from material identity. With ``heat_lan``, ``heat_nhc``, ``heat_bdp``, or ``heat_ttm``, the geometry must use grouping method 0 and exactly match the ensemble's ordered source and sink group IDs. Fractional-region ``heat_lan`` is rejected because the current mapping cannot identify those atoms from fixed group labels. For NVE, pure ``ttm``, and other unsupported bath-counter ensembles, the labels remain explicit metadata and are not checked against a thermostat.
* Optional ``bin_group method`` reuses fixed reference-layer labels from ``model.xyz``. Each label must equal the zero-based geometric bin ID calculated at pre-run.

Unknown, repeated, malformed, or missing required keys are errors. Group IDs and methods refer to the exact ``model.xyz`` group-label columns; the source/sink IDs should match the heat-bath groups configured for the run.

Geometry definition and outputs
-------------------------------

The current implementation accepts only a finite, positive-length orthogonal static box. Every periodic reference coordinate is wrapped into ``[0,L)`` before assigning bins. A nonperiodic reference coordinate outside ``[0,L)`` is an error; it is never clamped. ``deform`` and ``mc`` are rejected before the run; any other box/PBC change is rejected by a run-time guard. The geometry is frozen from wrapped atom positions at pre-run, after minimization and the run's integration initialization. This is a reference-layer mapping; atoms do not migrate between bins in this mode, and these outputs are not Eulerian cross-plane flux measurements.

The command creates these files once, refusing any existing path::

  <output_prefix>_geometry.json
  <output_prefix>_groups.dat
  <output_prefix>_bins.dat

The JSON metadata is version 2 and records the box matrix/PBC, selected axis, thickness, area, bin edges, physical ``interfaces_A``, independent ``sampling_planes_A``, group methods/IDs, mapping rule, reference-coordinate role, and units. Both coordinate arrays are normalized, sorted, and unique; their indices are separate. SHC output headers repeat the sampling-plane coordinate list and state this ID rule. ``groups.dat`` maps every zero-based atom ID to its bin, material and bath labels, active fixed/moving status, wrapped reference position, mass, and type. Its first comment line and JSON fields ``reference_positions_role=geometry_mapping_only`` and ``equilibrium_reference=external_required`` make clear that these positions define only the geometry mapping; they are not guaranteed harmonic equilibrium coordinates. ``bins.dat`` records boundaries, volume, reference atom count, material ID, bath bit mask (source=1, sink=2), and the physical-interface crossing flag.

Shared fixed-mapping temperature/energy profile
-----------------------------------------------

``compute_interface_profile`` reuses the ``compute_chunk`` GPU count, kinetic-energy, site-potential, and optional mass/momentum reductions. A GPU per-bin finalize step applies the same COM correction and temperature formula to each individual sample, then accumulates the block statistics on the GPU. It does not average momenta before COM correction. ``sample_steps`` is the sampling interval and ``samples_per_block`` is the number of samples per output block. ``remove_bin_drift`` is ``yes`` or ``no``; ``yes`` removes each bin's mass-weighted drift and subtracts three DOF for a populated bin. Atoms in the active ``fix`` and ``move`` groups are excluded from the profile. Thermostat atoms remain in its counts and energies, with ``bath_mask`` marking their reference bins so analysis can exclude them explicitly.

For this interface-profile mode, non-finite accumulated kinetic energy, mass/momentum sums, or COM correction fails closed. A negative corrected kinetic energy is clamped only within the count-scaled floating-point error envelope based on total and COM kinetic energy; a larger negative value is an error. Zero-DOF empty and single-atom COM-removed bins remain excluded from valid-temperature samples, while finite zero kinetic energy with positive DOF is a valid 0 K sample. The ordinary ``compute_chunk`` path is unchanged.

The file is version 3 and has 19 columns::

  step time_ps block_start_ps bin_id coordinate_min_A coordinate_max_A coordinate_center_A material_id bath_mask interface_crossing atom_count kinetic_energy_eV potential_energy_eV temperature_K dof samples temperature_samples bath_source_eV bath_sink_eV

Counts, energies, and DOF average over every sample. Temperature averages only samples with positive DOF, with that count in ``temperature_samples``; it is ``nan`` if there was no valid temperature sample. Bath counters are snapshots from the last sample in that output block, including a residual block at run end. Supported counter sources are ``heat_lan``, ``heat_nhc``, ``heat_bdp``, and ``heat_ttm``; other ensembles write ``nan``. Bath energy sign is ``system_to_bath``. Each complete block is reduced to one set of per-bin sums and copied to a preallocated host cache; the final incomplete block is also retained. All profile rows are written from ``post_run`` after the cached blocks are available. The action sizes that cache from the run step/sample settings and reports its CPU/GPU memory. A GPU data error is sticky within a block and is checked before caching; an invalid block stops the run with the first failing step/bin and its kinetic/momentum values. The legacy dynamic ``compute_chunk ... interface ...`` profile remains version 2 with its existing 17 columns and ordinary ``compute_chunk.out`` behavior is unchanged.

Using ``correct_velocity`` with this profile action alone remains allowed. That run-time velocity correction's kinetic-energy change is not included in thermostat bath counters, so a bath-power thermal-resistance analysis must account for that unrecorded energy separately.

Local VACF and VDOS
-------------------

``bin_lo`` and ``bin_hi`` select a zero-based half-open range ``[bin_lo, bin_hi)``. ``type_id=-1`` selects every atom type; otherwise select the zero-based type ID. Atoms assigned outside the chosen bins, in either bath group, or in active fixed/moving groups are excluded. The GPU ring stores each selected atom's three velocity components; it does not replace atom velocities with a bin center-of-mass velocity. Memory is bounded by the selected atoms and ``Nc`` history samples, plus per-bin correlation/spectrum buffers; the allocated GPU byte count is printed.

``block_samples`` must be at least ``2*Nc``. Complete blocks do not overlap, and the VACF accumulator is reset between blocks; an incomplete tail at run end is dropped and reported. Adjacent blocks are not guaranteed to be statistically independent. At block completion, the GPU divides each raw VACF lag sum by its own origin count and selected atom count, then uses that raw VACF for the VDOS kernel. Empty bins keep raw VACF/VDOS as ``nan``; a populated zero-velocity direction keeps raw VACF/VDOS at zero and normalized VACF at ``nan``. Non-finite data in a populated bin aborts at the block boundary before any result rows are written. The time step must remain constant throughout the run, and ``max_omega_rad_ps`` must not exceed the angular Nyquist limit ``pi/dt``. Frequency is angular frequency in rad/ps.

The action copies only the normalized raw VACF and VDOS for each complete block into preallocated run-sized CPU caches. It writes the VACF, VDOS and integral rows in ``post_run``; a process interruption before then leaves no interface output files. The CPU cache scales with ``complete_blocks * bins * directions * (Nc + num_omega)``. GPU memory remains bounded by selected atoms times ``Nc`` plus per-bin VACF/VDOS work arrays. Both CPU and GPU sizes are checked and reported before the run.

``<prefix>_vacf.out`` contains block times, samples, per-lag origin count, bin, selected type, direction, lag time, raw VACF, and its lag-zero-normalized value. Velocities are converted to A/ps. An empty bin is ``nan``. Non-finite data in a populated bin aborts at the block boundary instead of being written as a number. A populated direction with exactly zero velocity has raw VACF and VDOS equal to zero and zero spectrum integrals; only its lag-zero-normalized VACF is ``nan`` because ``C(0)=0``. Negative finite ``C(0)`` is retained in the raw VACF/VDOS and is not normalized. ``<prefix>_vdos.out`` contains the raw lag-zero correlation, the analytic integral of the Hann-windowed one-sided spectrum over the requested range (divided by pi), a trapezoid integral of the actual exported frequency rows (also divided by pi), and ``S(omega)=dt*[C(0)+2*sum(w_l*C(t)*cos(omega*t))]``. The full-Nyquist normalization is ``integral_0^Nyquist S(omega) d(omega)/pi = C(0)``. ``frequency_grid_underresolved`` marks grids with ``dOmega*tau_max > pi``; this is reported rather than silently treating the written rows as a resolved spectrum.

``compute_interface_dos`` and the shared ``compute_interface_profile`` consumer accept classical MD only. The DOS and SHC actions compare the actual ``time_step`` supplied to the force hook against the configured run step on every integration step and reject adaptive or changing steps. Their sample interval is calculated as that fixed step times ``sample_interval``. The reported global times are checked for finite, increasing values, but accumulated global-time differences are not used to infer or validate the step size.

Plane-resolved NEP SHC
----------------------

.. _kw_compute_interface_shc:

The optional action uses the same frozen reference geometry and every configured sampling plane::

  compute_interface_shc <sample_interval> <Nc> <block_samples> <numomega> <max_omega_rad_ps> <max_reference_displacement_A> [com] <prefix>

By default the displacement guard uses the original reference frame. For a
freely translating solid, insert ``com`` immediately before the prefix, e.g.::

  compute_interface_shc 20 100 250 201 157.079632679 2.0 com plane

At each sample, displacements from the initial coordinates are placed in a
common periodic image relative to the first atom's displacement. The guard
subtracts their mass-weighted mean over the entire structure and applies the
same minimum-image distance limit to every residual. Batch cases are independent.
The cutoff margin ensures that two in-bound displacements differ by less than
half a periodic length. A relative slip between materials is still tested.
Only the guard changes. Plane memberships, velocity histories, forces,
thermostat energy counters and the trajectory retain their original definitions.
This option does not remove convective motion from measured flux or detect
whole-box winding between samples. Use the default for a lab-fixed displacement
limit. Check for diffusion and relative material motion before enabling it.

It requires ``block_samples >= 2*Nc``, a constant step and sampling interval, and at least one sampling plane. The sampled coefficient is accumulated in the existing regular NEP radial, angular, and optional ZBL derivative kernels; the force, potential, virial, and integrator formulas are unchanged. Each sampling plane is counted independently, including a periodic seam plane. Use a single ordinary NEP or qNEP charge1/charge2 model, with optional ZBL, without DFTD3, using the regular large-box kernel. Only ``nve``, ``heat_lan``, ``heat_nhc``, ``heat_bdp``, ``ttm``, and ``heat_ttm`` ensembles are accepted. Small-box expansion, temperature-dependent NEP, other ensembles, external driving or force actions, and the run-time ``correct_velocity`` operation are rejected. ``correct_velocity`` changes kinetic energy without recording it in a thermostat counter; initial velocity setup and velocities supplied by ``model.xyz`` remain allowed. A periodic box must satisfy the exact NEP large-box criterion and ``rc + 2*max_reference_displacement_A < L/2`` in every periodic direction. Any non-finite coordinate/derivative, atom moving beyond the configured MIC displacement limit, or crossing bond missing its compact atom map, fails the run.

For qNEP use a fixed orthogonal fully periodic cell with ``rc + 2*max_reference_displacement_A < 0.4*L`` along the transport axis. Specify either ``kspace ewald`` or ``kspace pppm 0.5`` explicitly to compare backends. The spacing in this example is in angstroms and needs a convergence study. The lattice flux includes the local potential, charge-mode-dependent real-space and self terms, reciprocal-space electrostatics and the response of the charge network including mean-charge removal. Site electrostatic energy is half the product of charge and potential. PPPM uses the MD mesh and field interpolation, so the finite-grid force need not equal the exact derivative of the discrete energy. Compare against Ewald and check slab energy balance at the required resolution.

The periodic winding convention affects the absolute flux. Local bonds use the reference minimum image. Nonlocal interactions take the shorter arc on a ring of five equal reference sectors starting at coordinate zero. Charge response passes through the charge center before following its local descriptor bond. This convention fixes the common circulation left undetermined by slab energy differences. Keep the origin and winding convention consistent when comparing spectra. Each qNEP plane uses all atoms. By default its double-precision coefficient and shared velocity histories require approximately ``24*N*Nc*(plane_count+1)`` bytes on the GPU; ordinary NEP retains its compact selected-atom history. Four shared weighted field solves per sample determine the winding contribution. A nonzero plane reuses a winding-sector solve when its reference prefix is identical, with each plane reused for at most one sector; otherwise it adds one solve. A plane at zero reuses the winding contribution directly. The WPE observer skips per-atom virial reconstruction.

With WPE in the default single-GPU mode, MD forces remain supplied by WPE. GPUMD reconstructs plane coefficients on sampled coordinates using the same model. Regular NEP4 and NEP4-ZBL retain full neighborhoods of selected centers. qNEP needs a full-cell descriptor and field pass because the WPE binding lacks directed derivatives. Use a WPE build supporting ``WpeStageInfo.qnep_pppm_spacing``. Some 1.0.0 libraries silently ignore the spacing, and per-site energy conventions may differ. Run ``tests_regression/interface_native/test_qnep_shc.py`` before using a new library. Provide a single kspace setting before the run.

For ``ttm`` and ``heat_ttm``, the TTM grid remains on GPU 0; SHC is the lattice contribution only and excludes electronic heat transport. With ``ttm_work 1``, ``ttm_energy_exchange.out`` records per-cell cumulative lattice kinetic work from TTM kicks and the separately accumulated electron-grid coupling work; they are distinct quantities and need not coincide step by step. ``heat_ttm`` also reports source/sink bath counters.

For explicit distributed qNEP force calculation, set ``GPUMD_QNEP_GPUS`` to a positive integer, for example ``export GPUMD_QNEP_GPUS=2``. It defaults to 1 and selects visible device IDs 0 through count-1. The distributed path requires CUDA, a fixed-size orthogonal, fully periodic large box, and qNEP charge1 or charge2, optionally with ZBL. It partitions atoms along the longest box axis with a double halo and applies global charge-neutrality projection. PPPM explicitly partitions the xy transforms and z slabs, requiring at least two z planes per GPU; repeated probes reuse the same mesh. Ewald reciprocal space remains on GPU 0. BEC, DFTD3, and ``ti_liquid`` global-neighbor export are rejected.

With ``GPUMD_QNEP_GPUS>1``, ``gpumd-wpe`` explicitly switches its main force calculation to distributed GPUMD qNEP; the closed WPE library is not used for forces. The default single-GPU WPE path is unchanged. These implementation details do not establish true multi-GPU performance; validate on the intended hardware.

Check energy balance over the full production window. In charge1 the real-space Coulomb pair energy has a finite jump at the radial cutoff. Repeated crossings can produce a drift even with Ewald or a finer PPPM mesh. Compare the summed slab residual with the change in total lattice energy after accounting for bath and electron work. Do not assign a global drift to an interface flux.

Set ``GPUMD_QNEP_SMOOTH=1`` to enable C4 smoothing of the charge1 real-space Coulomb interaction; the default is ``0``. Charge2 is unchanged. For radial cutoff ``rc``, the switch is 1 at and below ``0.9*rc`` and 0 at and above ``rc``. Between these radii, let ``u=(rc-r)/(0.1*rc)`` and multiply the real-space pair potential by ``S(u)=u^5*(126-420*u+540*u^2-315*u^3+70*u^4)``; its first four derivatives vanish at both endpoints, and the corresponding derivative is included in the force.

This option does not modify the model file, but it changes the Hamiltonian and requires revalidation; the smoothed interaction was not used in training. It does not remove charge2 PPPM or TTM discretization errors. For single-GPU WPE, enabling charge1 smoothing switches the force calculation to native GPUMD. Specify ``kspace`` explicitly when comparing calculations.
For CUDA qNEP charge1/charge2, either environment option enables tiled SHC in both native ``gpumd`` and ``gpumd-wpe``, including ``ttm`` and ``heat_ttm``::

  export GPUMD_SHC_TILE_ATOMS=32768
  export GPUMD_SHC_GPUS=2
  gpumd  # or gpumd-wpe

``GPUMD_SHC_TILE_ATOMS`` is a positive maximum number of atoms per correlation tile. ``GPUMD_SHC_GPUS`` is a positive count of visible GPUs starting at device 0, no greater than the visible device or atom count; it defaults to 1. If the tile size is unset, it defaults to the smaller of 32768 and ``ceil(N/GPUMD_SHC_GPUS)``; an explicit maximum is also capped at that per-device share. Without either option the default history path is unchanged. Ordinary NEP and HIP reject these options.

The selected GPUs divide correlation work into atom tiles. With single-GPU qNEP force calculation, auxiliary GPUs can also evaluate independent electrostatic prefix fields. With distributed qNEP force calculation, ``GPUMD_SHC_GPUS`` only distributes the correlation work. The full requested ``Nc`` and double-precision histories and correlation sums are retained; floating-point reduction order can differ. Let ``P`` be the plane count, ``T`` the effective tile size, and ``W=Nc-1+min(Nc,64)``. The pinned host history uses ``24*N*(P+1)*W`` bytes; each selected GPU needs ``24*T*(P+1)*W`` bytes of tile scratch and ``16*P*Nc`` bytes of partial sums. GPU 0 additionally holds the current ``24*N``-byte velocity frame and existing coefficients and force buffers. Transfers over PCIe add time. With single-GPU MD each independent PPPM solver needs the full grid. With distributed MD each device holds its own grid partition, boundary layers, transpose buffers and cuFFT workspace. GPUMD's PPPM no longer has the former ``512^3`` mesh-point cap, but available memory, indexing and FFT limits still apply, and the internal limit of an external WPE library cannot be guaranteed.

The correlation is ``C(+lag)=sum_j a_j(t) dot v_j(t+lag)`` and ``C(-lag)=sum_j a_j(t+lag) dot v_j(t)``. The instantaneous flux sign follows the configured ``+axis`` crossing convention; it is not automatically oriented from source to sink. Complete blocks do not overlap and the correlation accumulator resets between blocks; incomplete tails are dropped. Adjacent blocks are not guaranteed to be statistically independent. For each plane the spectrum is ``j(omega)=dt/pi*[C0+sum_lag>0(C(+lag)+C(-lag))*cos(omega*lag*dt)]``. Its full-Nyquist analytic integral equals ``C0``. The action rejects a frequency grid whose spacing fails ``dOmega*(Nc-1)*dt <= pi``. It outputs both the analytic integral and the trapezoid integral of the actual frequency rows; for a partial range the integrals refer only to ``[0,max_omega_rad_ps]`` and are marked ``band_limited``. Spectral errors are standard errors over complete paired time blocks and are ``nan`` until at least two blocks exist.

The action requires at least one ``sampling_planes`` entry and writes one plane per ID from ``sampling_planes_A``; physical ``interfaces_A`` only label material transitions and M1 bins. It writes ``<prefix>_plane_flux.out`` (sampled plane flux and raw bath counters), ``<prefix>_shc_correlation.out`` (both correlation signs and origin counts), version 3 cumulative ``<prefix>_shc.out``, and ``<prefix>_shc_blocks.out`` (one spectrum row per complete block). All four headers identify the geometry JSON and the sorted sampling-plane coordinate list without changing their data columns. The correlation file keeps its six data columns and records the geometry source, area, sample interval, ``dt_ps``, ``Nc``, and ``block_samples`` in its header. The per-block spectrum columns are::

  block block_start_ps block_end_ps block_samples plane_id omega_rad_ps C0_W_m2 mean_flux_W_m2 analytic_integral_0_max_W_m2 exported_grid_trapezoid_0_max_W_m2 jomega_W_m2_per_rad_ps

Each per-block row reports the spectrum and mean plane flux from that same complete block. Its zero-lag correlation C0 is computed from the same cached per-sample plane flux as that mean; their agreement is not an independent validation. Bath-energy conservation remains a separate check. The existing cumulative spectrum output and its 18 columns are unchanged. Its spectrum columns are::

  block block_start_ps block_end_ps block_samples accumulation_start_ps accumulation_end_ps accumulation_samples block_count plane_id omega_rad_ps C0_mean_W_m2 C0_SE_W_m2 analytic_integral_0_max_W_m2 analytic_integral_SE_W_m2 exported_grid_trapezoid_0_max_W_m2 exported_grid_trapezoid_SE_W_m2 jomega_mean_W_m2_per_rad_ps jomega_SE_W_m2_per_rad_ps

The ``block_*`` fields describe only the current complete block. The ``accumulation_*`` fields and the 64-bit ``accumulation_samples`` describe all complete blocks represented by each cumulative mean and standard error. Do not filter cumulative rows by the current block time to remove an earlier transient; recompute from the per-block correlation file or use an independent run. Bath counters use the ``system_to_bath`` energy sign and are finite for ``heat_lan``, ``heat_nhc``, ``heat_bdp``, and ``heat_ttm``; other ensembles write ``nan``. They are not converted into a pass/fail heat-current comparison. Geometry and atom-to-slot mappings remain fixed to pre-run reference coordinates; this output is a reference-plane diagnostic and does not re-bin atoms by instantaneous positions.

During the MD loop, the action keeps per-sample plane fluxes in a preallocated GPU block buffer and does not write result rows; the tiled qNEP path also copies sampled history frames to host memory. At each complete block it checks the sticky error flags, copies the flux block and block correlation arrays to preallocated host caches, and continues with the next block. The incomplete tail is checked and its flux rows are retained at run end, while its SHC correlation is discarded. All result rows, transforms, and cumulative statistics are emitted from ``post_run``. A process interruption before ``post_run`` leaves no interface output files. The GPU plane-flux cache scales with ``block_samples * plane_count``; the host cache scales with ``sample_count * plane_count`` plus ``complete_blocks * plane_count * Nc * 2`` correlation values. The action checks element/byte arithmetic before allocation and prints its GPU and host cache sizes.

For scale, a short run with 100,000 samples, two planes, ``Nc=512``, and 2,000 selected atom-plane slots uses about 49 MB for the two GPU coefficient/velocity rings (plus fixed work buffers), 1.6 MB for cached plane-flux samples, and about 1.6 MB for 97 complete-block correlation pairs. GPU atom history depends on selected slots and ``Nc``; CPU output cache depends on the total sample count and complete blocks. Choose short local windows and a run length that fit host memory; output remains deferred until ``post_run``.

NEP displacement, missing-slot, non-finite derivative/coefficient/velocity errors remain sticky for one sampled block and are checked at its end; for a residual tail they are checked in ``post_run``. A detected force-side error aborts the run and reports the first sampled step. Non-finite accumulated plane flux or raw block correlation is checked after block D2H and reported as a block-result overflow; those reductions do not retain a first contributing step. Both cases abort before result rows are emitted.

Local atom snapshots
--------------------

``dump_interface_atoms <sample_steps> <samples_per_block> <bin_lo> <bin_hi> <prefix>`` selects the fixed reference atoms in ``[bin_lo, bin_hi)``. It retains bath, fixed, and moving atoms so their labels can be interpreted from ``<output_prefix>_groups.dat``. Rows contain wrapped/unwrapped positions, velocity after ``compute2``, the current per-atom force, and site potential; the 17-column schema and force semantics are detailed in :ref:`dump_interface_atoms <kw_dump_interface_atoms>`. Sampling gathers selected IDs only, reconstructs selected unwrapped positions from periodic image counts without enabling the all-atom unwrapped-position update, buffers the GPU block, and writes all complete and tail frames from ``post_run``. The header states that there is no t=0 frame and that the geometry reference is mapping-only; save the initial structure separately when needed. CPU memory grows with selected atom count times scheduled frame count, so this action is intended for short local windows.

Offline ``tools/interface_modal_power.py <dump> <reference.npz> <output> [--block-frames N]`` projects atom snapshots onto externally supplied real mass-weighted modes and reports modal residual power. Optional fully expanded symmetric modal IFC3/IFC4 arrays provide separate cubic/quartic power terms; they are supplied by the user, not inferred by this tool. Residual power does not identify individual decay events, lifetimes, quantum occupations, or cross-plane flux.

Scope
-----

This native implementation covers M0 fixed geometry, M1 fixed-mapping online profile, M2 local VACF/VDOS, and the large-box NEP and qNEP M3 plane-resolved SHC paths. The local atom dump can feed the offline modal-power tool described above and user-written M4 mode projections and M5 wavepacket analysis. M7 mean-free-path analysis and M8 mass-scaling mismatch control-variable analysis are also not implemented. Existing native input support and the FCP harmonic-reference limitations are listed in :doc:`interface_modes_native_contract`. ``tools/interface_analysis.py`` and its tests have not been updated to read the native profile version 3 or these VACF/VDOS/SHC files and remain incompatible.
