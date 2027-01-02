# Directional VDOS second moments

```
python tools/interface_vdos.py RUN NEW_OUTPUT --skip-ps 500 --batch-ps 50 \
  --zero ZERO_RUN --zero-skip-ps 0 --temperature-K 300
```

`RUN` and `ZERO_RUN` may each be a single output directory or a directory
of consecutive `p00`, `p01`, ... restart segments. The output directory must
not exist. Each segment needs `geom_geometry.json`, `geom_groups.dat`, and
all its type-resolved `*_vdos.out` files. Selections must cover all active
types in any selected bin, and selections may not overlap. Active atoms have
zero bath, fixed, and moving flags. The tool counts them per bin/type and
rejects different masses within a type/bin, because the type-averaged VACF
cannot resolve those masses. Empty bin/type channels are excluded; a bin
with no selected active atoms is absent from the CSV. Driven and reference
geometries, selected channels, active counts, and masses must match.
Geometry checks include the transport axis, PBC, physical interfaces, plane
coordinates and box/bin dimensions. Spectra are read in bounded chunks;
the retained per-block channel results still grow with the number of blocks.

The per-direction kinetic energy is `0.5 * 1.0364269656262175e-4 *
count * mass_amu * integral(S dω/π)` eV, summed over types for the combined
row (`type_id=-1`). Nonnegative type IDs retain type-resolved values. The
`sum` direction adds x, y and z before calculating any ratio. The last band
integrates the complete zero-to-Nyquist grid. Other band edges are in THz,
interpolated on the exported angular-frequency grid; specify a different
set with `--edges-thz 0 5 10 25`. A finite-window VDOS can have negative
band integrals, so these are diagnostics rather than guaranteed positive
spectral populations.

The result `vdos.csv` contains batch means and standard errors. Only complete
VDOS blocks aligned with the skip and batch boundaries enter a batch; trailing
partial batches are excluded. Driven and equilibrium runs may have different
lengths and different warmup exclusions. With a reference, `T_band_K` is the
specified reference temperature times the ratio of driven to equilibrium
band energy, separately for each bin, direction, type and band. For the sum
direction it is the ratio of directional sums. Nonpositive reference band
energies are flagged and produce NaN. The uncertainty uses first-order
propagation of independent driven/reference batch SEs; it is undefined for a
single batch and does not account for correlated trajectories or uncertainty
in the supplied temperature. Band ratios are effective diagnostics, not
proof of a local thermodynamic temperature or quantum mode occupation.
