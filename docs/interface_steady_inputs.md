# AlAs/GaAs steady-state input generator

Run from a shell in the repository; paths may be absolute:

```text
python tools/interface_steady_inputs.py OUTPUT REFERENCE_MODEL_XYZ NEP_TXT [--al-mass M] [--warm-steps N] [--production-steps N]
```

`OUTPUT` must not exist. The reference must be the 6×6×40 heterostructure model with the expected species, positions, masses, velocities and three group columns; the supplied potential must begin `nep4 3 Al Ga As`. The generator reads its box and species masses, writes an ideal zincblende structure with a one-eighth-cell z offset, and copies the supplied potential without modifying it. It creates no jobs and does not run GPUMD. `--al-mass` changes only Al atomic mass, not its species or potential parameters.

The heterostructure contains 160 conventional cells along open z, 80 of each material; pure AlAs and GaAs each contain 83. Each end has one fixed cell and two bath cells. This leaves 77 active cells on either side of the interface and 77 in each pure reference. The earlier idea of 86 pure cells would leave 80 active cells, not 77. Transverse cell dimensions and longitudinal cell height are taken from the reference. The bin width is adjusted upward by one floating-point ULP to avoid an extra empty tail bin; generation fails if that does not produce the intended bin counts.

Each system has `plus10`, `zero`, and `minus10` cases. Warm and production stages both use the case's `heat_lan` half-bias (300±10 K or 300 K), with independent initial velocity seeds. The model has no stored velocities; GPUMD initializes them for the warm run. Run the warm stage first, then copy its final `restart.xyz` to the corresponding `production/model.xyz` before starting production. Keep the stages in separate processes: production times and cumulative bath counters then begin at the local segment origin. The generator intentionally does not populate production `model.xyz`.

Default warm/production durations are 1,000,000 and 5,000,000 one-femtosecond steps. Warm steps must be a multiple of 1,000 so a final restart is written; production steps must be a multiple of the 5,000-step SHC/VDOS block. Each production input requests fixed-reference geometry, the 19-column profile, type-resolved VDOS and plane SHC. Pure-material active type IDs follow GPUMD's mainline NEP species compaction: cation 0, As 1; the three-species heterostructure uses Al 0, Ga 1, As 2. `manifest.json` records the dimensions, masses, durations and seeds.

Output can be large: long runs produce many text VDOS and SHC rows. Choose sampling and segment lengths according to available storage and analyze convergence before interpreting results. In particular the SHC reference displacement bound of 2 Å is a run-time validity condition and may stop a long trajectory; it is not a convergence guarantee. The matched length and prescribed bias do not establish steady state, transport convergence or force-field validity.
