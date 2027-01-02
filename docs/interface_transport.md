# Interface transport block analysis

Run from the repository:

```
python tools/interface_transport.py RUN OUTPUT --skip-ps 500 --batch-ps 50
python tools/interface_transport.py PLUS OUTPUT --skip-ps 500 --batch-ps 50 --zero ZERO --minus MINUS
```

`RUN` is a directory with profile v3, geometry, SHC block spectra and plane
flux files, or a parent with consecutive numeric `pNN` segment directories.
The output directory must not exist. Segment-local times and bath counters
may restart; global warmup is counted over the concatenated segment durations.
Compared runs must share axis, PBC, physical interfaces, sampling planes and
box/bin geometry. The SHC band integral uses dω; VDOS uses dω/π.
The warmup and batch boundaries must coincide with complete SHC blocks.
Trailing incomplete batches are excluded. Choose statistically meaningful
batch lengths; reported SE is the sample standard deviation of batch means
excluded when only one batch exists (reported as NaN). Blocks need not be
independent, so SE is not a guarantee of convergence.

Default bands have boundaries 0, 6, 6.5, 7.5, 9, 10.5, 12.5, 25 THz. Use
`--edges-thz 0 5 10 25` for different boundaries. The program interpolates
band edges on the angular-frequency grid and integrates in rad/ps. `bands.csv`
contains signed plane/band fluxes in W/m²; `adjacent.csv` uses paired batches
for right-minus-left and its SE. `closure.csv` compares integration from zero
to Nyquist with the same-window sampled plane flux; it does not establish
physical convergence. `bath.csv` reports independent system-to-bath signed
work differences divided by elapsed time and cross section. Each segment
starts with zero counters. `storage.csv` reports
adjacent slab energy slopes and sampled plane differences, including their
sum as a continuity residual. Slopes are fitted within complete SHC blocks,
then averaged in batches. Planes must coincide with profile bin edges; slabs
containing bath bins are rejected because bath work is not included. Profile
energies are block averages rather than exact boundary values. In these
archives `remove_bin_drift` is enabled, so the estimated kinetic energy and
storage are approximate, not an exact microscopic energy balance.

With three runs, `comparison.csv` gives (+ − −)/2 and (+ + −)/2 − zero,
with uncertainty from aligned batchwise combinations. These are time-aligned
statistical comparisons; paired interpretation requires the user to supply
appropriately matched runs and signs. Geometry and complete-window coverage
must agree. No additional simulation is run by this tool.
