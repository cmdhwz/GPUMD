# NEP and qNEP force dispatch

The force evaluator reads the two polynomial degrees from the potential. Changing
`basis_size` in a trained model without converting its coefficients corrupts the
model. No model conversion is needed to use these kernels.

* The native qNEP evaluator splits radial and angular descriptor work. Each radial
  contraction needs `num_types * (basis_size_radial + 1)` rows of scratch. When
  that exceeds the available angular scratch, the pair kernel evaluates the
  original expression. The angular tile uses 32 centers and the model's actual
  harmonic and invariant counts. Tiles above 48 KiB take the untiled path.
  Small cells retain explicit periodic image displacements, including self-images.
* Common qNEP layouts have compile-time specializations. Other basis pairs use
  runtime degrees. The native NEP large-cell compact angular kernel supports
  independent radial and angular channel counts and degrees for the four
  angular orders plus q222. Other invariants use the general NEP evaluator.
* The model trainer accepts radial degrees 0–16 and angular degrees 0–12.
  Inference buffers hold up to 17 terms per expansion. Descriptor dimension,
  angular scratch and neighbor-capacity checks remain active.
* Native fixed-cell batches with a common grid and cell use real PPPM FFTs.
  Mixed cells retain paired complex transforms. Identical consecutive
  cells within a mesh group may share reciprocal geometry. Charge grids and
  transforms remain separate. The initial NPT stress and subsequent pressure
  updates use total virials. Explicit per-atom energy or virial dumps request
  all fields on their sampling steps.

For a single native PIMD trajectory, including pressure control, run
`GPUMD_PIMD_BEAD_BATCH=1 ./gpumd` to evaluate beads together. The log reports
`Single PIMD: native force batch` when active. With the variable unset the
single-trajectory driver uses the original bead loop. The packed evaluator
allocates a second force model. Values above 1 limit the buffer width in beads.
For example, `GPUMD_PIMD_BEAD_BATCH=4` evaluates at most four at once. Check available
GPU memory first. It supports one NEP4, NEP4-ZBL or qNEP charge1/2 potential,
standard trajectory and thermodynamic outputs and the proton ring observer.
WPE builds, charge/BEC dumps and
unsupported commands retain the original loop.

## Local verification

`tests_pytest/test_nep_basis_dispatch.py` compares identical polynomial
expansions padded with zero coefficients. It checks forces, atomic energies and
nine virial entries for NEP and qNEP, including unequal channel counts, small
periodic cells and an additional angular invariant.

The local RTX 3060 Laptop GPU build used CUDA sm_86. The timing cases used the
four-species salt-ice qNEP charge2 model with 54 descriptors, basis degrees
8 and 10, PPPM spacing 0.6 Å, a 0.1 fs step and thermodynamics every step.
Times below are median elapsed seconds for three alternating pairs of
48-step processes, including setup and output. The batch comparison used
the pre-change executable. The single-ring comparison used the updated
executable with the optional bead batch disabled and enabled.

| Case | Reference (s) | Optimized (s) | Ratio |
|---|---:|---:|---:|
| NPT, 2 rings × 4 beads × 3080 atoms | 5.662 | 1.689 | 3.35 |
| NVT, 2 rings × 4 beads × 770 atoms | 1.604 | 1.099 | 1.46 |
| NVT, 1 ring × 4 beads × 3080 atoms | 1.080 | 1.030 | 1.05 |

Single-ring results varied across runs. These timings do not establish
long-trajectory throughput or scaling to other GPUs. Separate eight-step
comparisons used per-atom dumps every fourth step. Across the tested batch
PPPM and Ewald cases the relative L2 force difference was below 5e-7 and
the maximum absolute pressure component difference was below 8e-7 GPa.
