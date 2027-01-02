# Interface spectral band integration

`tools/interface_spectra.py` integrates the per-block `compute_interface_dos` VDOS output or `compute_interface_shc` **block spectrum** output. Run once per desired band; CSV goes to standard output.

```sh
python tools/interface_spectra.py dos interface_vdos.out --type 0 --mass-amu 15.999 --band 2 5 > dos_band.csv
python tools/interface_spectra.py shc interface_shc_blocks.out --upstream 0 --downstream 1 --band 2 5 > shc_band.csv
```

Bands are ordinary frequency in THz, converted to angular frequency in rad/ps using omega = 2 pi f. Bounds must lie inside the exported grid. Linear interpolation at both bounds and trapezoidal integration are applied to the written spectra. Grids must be strictly increasing, finite and identical across all input channels. No extrapolation is performed.

For DOS, each block, bin and Cartesian direction yields integral S(omega) d omega / pi in A²/ps², using the raw `vdos_A2_ps` column, and the directional kinetic-equivalent temperature m times this value divided by kB, in K. Supply the mass in atomic mass units for the selected type; mixed-type output (`type_id -1`) is rejected. This directional quantity is not necessarily a thermodynamic temperature; finite windows, spectral leakage, resolution and truncated frequency ranges affect the result, and individual band values can be negative.

For SHC, each block yields the integrals of `jomega_W_m2_per_rad_ps` for the chosen planes and their downstream minus upstream difference, in W/m². The planes must be paired by block and block times; choose their physical ordering consistently with the simulation's +axis sign convention. The spectral difference is a descriptive plane-to-plane comparison, not a scattering rate or a mode assignment. Inspect geometry, steady state, block uncertainty, sampling and frequency resolution independently.

The same commands also accept `NEMD1 DOS` and `NEMD1 SHC` compact files. They
must contain their final spectrum record: incomplete or truncated files are
rejected. The compact output CSV identifies each **merged record** by
`record`, `record_block_count`, `record_start_ps` and `record_end_ps`. The
correlation coefficients have already been averaged over that count by the
writer; they are not divided by count again and cannot be treated as separate
independent blocks. No per-step plane flux, bath power, or energy closure is
inferred from them. Empty DOS channels remain NaN.

For compact data the band is integrated analytically from the recorded lag
coefficients, without expanding the full frequency grid. The lag integral is
`(sin(omega_hi*tau)-sin(omega_lo*tau))/tau`, with the zero-lag limit
`omega_hi-omega_lo`. SHC stores `C0, C+1, C-1, C+2, C-2, ...` in W/m²;
its contribution is `dt/pi` times the integral with each positive and negative
lag coefficient included. DOS stores the raw averaged VACF reconstructed by
`nemd_compact.read`; lag zero has factor 1, later lags factor 2 and use the
actual window `(1+cos(pi*lag/(Nc-1)))/2`. DOS uses `dt/pi` to obtain the
velocity-squared band integral and applies the selected single-type mass for
the kinetic-equivalent temperature. The compact analytic integral can differ
from the trapezoidal integral of the exported finite frequency grid used for
text input. Both are finite-window spectral diagnostics.
