# Traveling-wave projection

Run `python tools/interface_wave.py DUMP REFERENCE.npz OUTPUT [--block-frames 64]`.
The input is the 17-column `dump_interface_atoms` output and an external NPZ
containing `atom_id`, `mass_amu`, `equilibrium_A`, `eigenvectors`,
`omega_rad_ps`, `vg_z_A_ps`, `partner`, and scalar `volume_A3`. Atom IDs must
be sorted exactly as in the dump; equilibrium positions must be in the same
unwrapped coordinate frame. Modes are complex orthonormal mass-weighted rows.
`partner` contains zero-based distinct time-reversal indices. Partners must
have equal positive frequency, opposite group velocity and conjugate vectors
up to an arbitrary complex phase. All supplied modes must be closed under
pairing. Zero-frequency and self-conjugate modes are unsupported.

For Q = e† sqrt(m) u and V = e† sqrt(m) v, the directional complex amplitude
is `(omega*Q + i*V)/sqrt(2*omega)`. Per-mode energy is
`1.0364269656262175e-4 * omega * |amplitude|²` eV. Summing over the full
mode list counts the energy once: the conjugate spatial partner represents
the opposite traveling direction, not another copy of the same excitation.
The classical occupation is energy/(hbar omega), with no zero-point term;
it is not a measured quantum population. The signed flux contribution is
energy times `vg_z_A_ps` divided by volume, in eV/(ps Å²); this bulk-mode
estimate is not a microscopic interface flux. Negative group velocity can
occur for either sign of wavevector. Amplitude phase depends on the supplied
mode gauge; compare phases only under a common reference.

The loaded reference caches mass factors and the conjugated projection basis; treat its arrays as immutable and reload it after changing masses or modes.

The output has one row per frame and mode with frame, step, time, mode,
group velocity, real and imaginary amplitude, energy, classical occupation
and flux. Work is bounded by block size and output is refused if it exists.
Additional commands:

```
python tools/interface_wave.py summary DUMP REFERENCE OUTPUT [--bulk BULK_DUMP] [--sed SPECTRUM.npz] [--max-frames 100000]
python tools/interface_wave.py response REFERENCE OUTPUT --perturbed P1 --control C1 --injected-eV E1 [--perturbed P2 --control C2 --injected-eV E2]
python tools/interface_wave.py wavepacket MODEL.xyz REFERENCE AMPLITUDES.npz OUTPUT.xyz REPORT.json
```

`summary` pairs opposite group velocities, reports plus/minus energy and
occupation, half-sum and half-difference, signed flux, and, when supplied,
excess relative to a bulk dump with exactly matching frame/step/time and the
same modal reference. The complex normalized cross-coherence is
`mean(a_plus * conj(a_minus))/sqrt(mean(|a_plus|²)*mean(|a_minus|²))`;
its magnitude is independent of individual eigenvector phase choices, while
its complex phase depends on the supplied basis convention. This measures
coherence of the two chosen amplitudes and is not a transport rate. Uniform
time spacing is required. Zero-velocity pairs are omitted.

Optional SED output contains the finite-window FFT power of these modal
amplitudes, signed frequency, peak and linearly interpolated half-maximum
widths, frequency resolution and edge/zero-power/resolution flags. Its
rectangular-window widths are indicative finite-record diagnostics, not
intrinsic linewidths or lifetimes. The mode frequencies must be below the
sampling Nyquist frequency. SED memory scales with modes times frames;
`--max-frames` caps the number of frames and rejects larger inputs.

`response` compares aligned perturbation/control pairs frame by frame and
outputs each mode's energy difference divided by its pair's injected eV.
The reported mean and SE are across pairs; one pair has undefined SE. The
injected energy is supplied by the user and must be positive. Trajectories
must have exactly matching frame, step and time labels.

`wavepacket` reads NPZ key `amplitude` (one complex number per mode), adds
its real displacement and velocity superposition to the selected atoms of
an extxyz model, and preserves all other fields including masses and groups.
GPUMD atom IDs are zero-based model row indices, regardless of any extra id
column. Model positions and the reference equilibrium must use the same
unwrapped image; the tool cannot infer or correct a different image. Model
velocity is Å/fs and dump velocity is Å/ps. The JSON report gives harmonic
energy change relative to the supplied model, the isolated packet energy,
and their interference contribution. The mode reference need not span the
entire atomic space, so the reported change applies to the supplied modal
subspace. No dynamics are started. Every output must be a new path.
