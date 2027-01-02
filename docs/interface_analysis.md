# Interface NEMD analysis

## Native implementation status

The native path has M0 shared fixed-reference geometry, M1 fixed-mapping profile output, M2 per-atom local VACF/VDOS, and M3 plane-resolved SHC for a single supported large-box NEP4 or qNEP potential. Geometry JSON version 2 keeps physical `interfaces_A` separate from `sampling_planes_A`; M1 crossing labels use the former, and SHC plane IDs use the sorted latter. M2 caches complete-block raw VACF/VDOS on the host and writes rows from `post_run`; its v1/v2 data columns are unchanged. M3 adds `*_shc_blocks.out` with each block's spectrum and mean flux while retaining cumulative v3 `*_shc.out`. The separate legacy `compute_chunk ... interface ...` output remains version 2 with 17 columns. `compute_interface_profile` writes version 3 with 19 columns; see [the native input/output contract](../doc/gpumd/input_parameters/interface_geometry.rst).

`tools/interface_analysis.py` reads legacy profile versions 1 and 2 and shared profile version 3. Its comparison workflow selects one interior physical interface using `interface_coordinate_A`, including in periodic geometries with multiple interfaces, and accepts pure-reference profiles without interfaces. Both side regions and fit intervals must remain within the adjacent interface or box boundaries, with unambiguous material labels; wrapping regions are rejected. It excludes bins marked as baths or interface-crossing. It does not analyze local VACF/VDOS/SHC output.

## Online profile

In `run.in`, the opt-in command is:

```text
compute_chunk <sample_steps> <samples_per_block> bin/1d <x|y|z> lower <bin_width_A> interface <interface_A> <lower_id> <upper_id> <remove_bin_drift_yes_no> <new_output_file>
```

It writes one row per bin per output block from `post_run`. Each sample's raw bin reductions are finalized and accumulated on the GPU, with one host copy for each completed or residual block. The profile cache is bounded by the configured run length and contains only per-block/per-bin sums and metadata; an interruption before `post_run` can leave only the file header. It assigns bins by current coordinates, labels bins that straddle the interface `-1`, excludes atoms in active `fix` and `move` groups, and writes block averages of atom count, thermal kinetic energy, site potential energy, temperature, and degrees of freedom. `yes` subtracts each bin's mass-weighted drift and removes three degrees of freedom for each populated bin. Temperature is averaged only over samples with positive degrees of freedom; version 2 adds `temperature_samples` and writes `nan` when no temperature sample was valid. Other quantities still average over every sample. Bath energies use GPUMD's system-to-bath sign: source energy decreases while the source supplies heat, and sink energy increases while the sink removes heat. The counters are snapshotted at each sampling step, so a final partial block reports counters corresponding to its own `time_ps`. This output is available for `heat_lan`, `heat_nhc`, and `heat_bdp`; other ensembles write `nan` counters.

The output filename must not exist. Each legacy version 2 profile begins with `#` metadata, including the timestep, sample/block stride, bin geometry, cross-sectional area, PBC flags, static orthogonal geometry validation, material IDs, drift choice, time/energy sign convention, and column names. Interface profiles require an orthogonal, unchanged box and unchanged PBC for the run. Length is 脜, time ps, energy eV, temperature K, and area 脜虏. Time is converted from GPUMD natural time using its source constant. Version 2 has 17 columns and includes `temperature_samples`; the version 3 shared fixed-mapping profile has 19 columns and adds the geometry-derived `bath_mask` and `interface_crossing` fields.

## Python post-processing

The profile parser and analysis have synthetic regression coverage; validate physical results against independent trajectories and convergence tests.

Run:

```text
python tools/interface_analysis.py examples/interface_nemd/analysis.json
```

The JSON file lists the heterostructure and pure-material profiles, the steady-state time window, block length, material-side fit regions, pure-reference coordinates, and a `power_fraction` for each trajectory. The transverse area is read from the profile metadata; an optional `area_A2` value is checked against it. `power_fraction=0.5` represents an explicitly configured symmetric two-path periodic geometry; use `1.0` for a single path or the physically justified path fraction for another geometry. The script does not infer periodic path multiplicity; use a measured fraction or justify a symmetric-path assumption. Optional per-run `bath_regions_A` entries are coordinate intervals supplied by the user; overlapping fit or segment intervals are rejected, and bath-overlapping profile bins are excluded from spatial estimates. For version 3, bins marked by `bath_mask` are also excluded and fit or segment intervals overlapping them are rejected.

The script writes:

* `interface_resistance.out`: fitted interface-side temperatures, bath powers, energy-balance diagnostic, flux, and interface resistance.
* `interface_segment_resistance.out`: optional arbitrary same-material endpoint intervals from the `segments` list, with propagated temperature and flux errors.
* `interface_kappa_profile.out`: cumulative endpoint resistance/conductivity, sliding weighted-gradient fit, local conductivity, fit quality, and block errors.
* `interface_comparison.out`: pure-material versus heterostructure excess resistance and conductivity ratio, with local mean temperatures from the configured material-side `fit_A` intervals, the intervals and bath exclusions used, powers, areas, power fractions, and boundary labels for each run. Different powers are allowed. Without `comparison_temperature_tolerance_K`, each row says `NOT_CHECKED`; with it, each row says `MATCHED` or `NOT_MATCHED` based on the local mean-temperature difference.
* `interface_analysis.svg`: six-panel vector plot with time-block error bars.

The cumulative estimate uses the fitted temperature extrapolation at the interface separately on each side. Local conductivity uses a sliding weighted line fit. Segment conductivity uses endpoint temperatures. These are distinct estimators and are not averaged together. Fit regions must exclude thermostat-contact bins and any interface-straddling bins; configured bath intervals are checked explicitly.

The bath-power convention is:

```text
s_source = slope(E_source_raw, t)     # system-to-bath, eV/ps
s_sink   = slope(E_sink_raw, t)       # system-to-bath, eV/ps
P_hot    = -s_source
P_cold   = -s_sink
P        = (P_hot - P_cold)/2
balance  = abs(P_hot + P_cold)/(abs(P_hot) + abs(P_cold))
J        = P * power_fraction / area
```

Flux uses `1 eV/(ps 脜虏) = 1.602176634e13 W/m虏`; conductivity uses `1 eV/(ps 脜 K) = 1602.176634 W/(m K)`. The actual target temperature, run labels, boundary conditions, area, and path fraction must be recorded in the configuration. The script reports `eta = kappa_hetero/kappa_pure`; a ratio above one is a matched finite-size comparison, not evidence by itself of a changed intrinsic IFC.

Frames are intended to enter a steady-state window only when `block_start_ps >= start` and `time_ps <= end`. Versions 2 and 3 use `temperature_samples` for valid-temperature weighting.

Within each complete block the analyzer refits bath power, builds that block's temperature profile, and recomputes interface, cumulative, segment, and local conductivity results. Their standard errors come from those paired block results, so shared temperature/flux variation stays paired. Pure-reference trajectories are independent and their errors are combined with `hypot`. A single complete block is rejected; an invalid or zero local gradient yields `nan` conductivity/error rather than a finite precision estimate. Choose a block length longer than the relevant correlation time and repeat with longer blocks before interpreting precision.

## Scope and validation boundary

For native single-trajectory runs, the presence of `compute_interface_shc` selects the plane-aware NEP4 or qNEP solver for the input, including equilibration. Without that command the original force path remains active. Use the same solver settings for matched controls. WPE builds use a separate reconstruction on sampled steps. qNEP requires full periodicity and a static large box. See the [input restrictions](../doc/gpumd/input_parameters/interface_geometry.rst), [band integrals](interface_spectra.md) and [AlAs/GaAs workflow](../examples/interface_nemd/AlAs_GaAs.md). The local atom dump supports offline real-mode projection and signed cubic and quartic powers given external reference data. These outputs do not directly measure scattering event rates, traveling-wave transmission probabilities or mean free paths.

Native C++ assertions and GPUMD runtime fixtures use an explicit `GPUMD_EXECUTABLE`; the multi-thousand-step heat_lan power check is opt-in and uses a documented, uncalibrated 20% plus three-block-SE tolerance. The bath-counter sign, independent plane fluxes, and NVE slab energy balance still require execution on a provisioned GPU build.
