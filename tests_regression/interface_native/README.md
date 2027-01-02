# Unified host-only native tests

This CMake project builds the M0 geometry helpers, M1 profile math, M2 VACF normalization, M3 SHC/time/statistics assertions, and the M4 local atom pack helper with C++14. It has no CUDA language, GPU, Python, or added dependency requirement. The M4 runtime output verifier is built as a utility target, not registered as a no-input CTest.

Configure and run from the repository root:

```text
cmake -S tests_regression/interface_native -B build/interface_native
cmake --build build/interface_native --config Release
ctest --test-dir build/interface_native -C Release --output-on-failure
```

For a single-configuration generator, set `-DCMAKE_BUILD_TYPE=Release` during configure and omit `-C Release` from CTest. `tests_regression/interface_geometry_m3/CMakeLists.txt` remains the separate CUDA NEP consistency entry point.

CTest always registers a host Nyquist input round trip. Its fixture setup runs `interface_native_fixture_prepare` to generate an NVE `run.in` under `host_fixture_nyquist` in the build directory; CTest's `FIXTURES_REQUIRED` ordering then runs the verifier's `nyquist_input` mode against that file. This checks the requested value against the production `PI`, time conversion, and sampling helper without launching GPUMD or deleting the directory recursively.

The local atom dump runtime fixture is under `tests_regression/interface_atoms/runtime/{baseline,local_only}`. Run each `run.in` in its fixture directory with a GPU-enabled GPUMD build, then invoke the built `interface_atoms_runtime_verifier` from `runtime` with both output paths. The local-only fixture also checks a later run's unwrapped image history. Exact commands are in `tests_regression/interface_atoms/README.md`.

The native interface fixture preparer and verifier are host C++ targets and do not link GPUMD. To register actual GPUMD runtime tests, configure with `-DGPUMD_EXECUTABLE=<absolute-path-to-gpumd>`; a nonempty path that does not name a file is a configure error. CTest registers the short NVE/profile/SHC check, explicit-empty-SHC rejection, geometry split and legacy fallback checks, global/grouped `correct_velocity` rejection with SHC, and a profile-only positive case with global `correct_velocity`. The 60,000-step `heat_lan` sign/current check is separately opt-in with `-DGPUMD_RUN_LONG_INTERFACE_TESTS=ON`. All fixture files and outputs are generated below fixed mode directories under the CMake build runtime directory, and the carbon NEP model is read from the repository fixture without being copied.

The NVE verifier checks the fixed reference-bin energy change against trapezoidal integration of `Q_left-Q_right`, verifies M1 interface-crossing labels against an empty physical-interface list despite two nonempty bulk sampling planes, and independently compares same-block mean flux, C0, and a full-Nyquist trapezoid recomputed from the exported frequency rows. The separate geometry split test puts one physical plane inside bin 1 and a sampling plane inside bin 4; the profile must flag only bin 1 while SHC reports the sampling coordinate. The legacy test omits `sampling_planes`, provides physical coordinates in `7,3` order, and verifies sorted fallback in metadata, M1 labels, and SHC plane IDs.

The profile-only `correct_velocity` positive case also checks finite sample time, kinetic/potential energy, temperature, positive DOF, nonempty bins, and absence of SHC files. The explicit-empty-SHC and two correct-velocity rejection cases verify that geometry JSON, groups, bins, profile, and SHC outputs were all absent at rejection.

The opt-in heat fixture uses nonperiodic z and transverse periodicity, 10,000 warm-up steps, then a 50,000-step candidate production window (reported steps 10001-60000), split into 20 blocks of 2,500 steps and two halves. It computes `P_in_source=-s_source`, `P_in_sink=-s_sink`, and `Q_bath=(P_in_source-P_in_sink)/2`. Both half windows check each signal against its block variability, paired source/sink and plane/bath residuals, half-to-half bath/plane stability, and blockwise total-energy slope. A residual whose paired block-SE exceeds its explicit budget fails as statistically insufficient; adjacent blocks are not assumed independent confidence intervals. The earlier 10,000-step production window failed with `statistics_insufficient`. The longer window retains the original residual, stability and standard error thresholds. These all-carbon fixtures test Action/geometry plumbing, not a heterogeneous-material model or material transport acceptance.

The fixture preparer derives the 0.5 fs full-Nyquist request from GPUMD's `TIME_UNIT_CONVERSION`, the production `interface_sample_interval_ps` helper, and the shared `PI` constant; the verifier repeats that calculation from `run.in`. With SHC enabled, `correct_velocity 10` and grouped `correct_velocity 10 1` must fail with the specific unrecorded-energy diagnostic before geometry or SHC output files are created. The profile-only runtime mode confirms that `correct_velocity` remains available when SHC is absent. Initial velocity setup and velocities read from `model.xyz` are not rejected.

Set `GPUMD_WPE_EXECUTABLE` to register WPE smoke and M3 positive runtime fixtures. The smoke exercises geometry, profile, DOS, and atom dump; M3 uses the native NVE verifier on sampled GPUMD NEP reconstruction from the same regular NEP4 or NEP4-ZBL model and WPE coordinates. Each selected center retains its full radial and angular neighborhood. WPE remains the MD force provider. These fixtures require a working GPU and do not establish physical transport validation.

For qNEP run `python3 tests_regression/interface_native/test_qnep_shc.py <gpumd> <gpumd-wpe> [existing-work-directory]`. It compares charge1 and charge2 on 1,080 BaTiO3 atoms with Ewald and PPPM (1.0 and 0.5 angstrom), checks three NVE slabs including the periodic seam, Nyquist integrals, mesh refinement, backend agreement and heat-TTM exchange. The WPE library must honor the PPPM mesh-spacing field. The modern CUDA 12.8.1 WPE 1.0.0 build passed locally. The older library with the same version string failed the cross-backend comparison.

To exercise the explicit distributed path on two real CUDA GPUs with both executables, run:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export GPUMD_QNEP_GPUS=2
export GPUMD_TEST_REAL_GPUS=2
python3 tests_regression/interface_native/test_qnep_shc.py /path/to/gpumd /path/to/gpumd-wpe

unset GPUMD_TEST_REAL_GPUS GPUMD_QNEP_GPUS
CUDA_VISIBLE_DEVICES=0 python3 tests_regression/interface_native/test_qnep_shc.py /path/to/gpumd /path/to/gpumd-wpe
```

For three GPUs, expose `0,1,2` and set both counts to `3`. The test-only `GPUMD_TEST_REAL_GPUS` checks that both counts match, distributed qNEP starts, and each PPPM rank reports its own visible GPU ID. It also checks that `gpumd-wpe` reports using GPUMD for distributed forces. The single-GPU control unsets both counts so the WPE executable uses the library for forces.

Repeat the distributed run on GPUs with peer access (P2P) and on a machine without P2P. Run the [standalone PPPM tests](../interface_geometry_m3/README.md) on both configurations as well. The log checks establish device selection only. Actual transfer performance requires measurement on the target hardware.

The qNEP test uses 64 steps per case. NVE uses 0.2 fs. Heat-TTM uses 0.05 fs to resolve stochastic forcing with a 4 fs thermostat relaxation time. For each slab it compares the integrated incoming minus outgoing power with the change in kinetic plus site energy, adding signed system-to-bath counters and subtracting actual lattice kick work. The six electron cells and six fixed bins coincide in this short fixture. In a general trajectory, verify cell crossings and bath membership before applying this balance.

For the standalone heat-TTM work and bath-counter fixture, run `python tests_regression/interface_native/test_ttm_work.py <gpumd> <fixture_prepare> <carbon_model>` with paths to the GPU executable, built fixture preparer, and carbon NEP model. It checks cumulative per-cell lattice kick work and electron-grid coupling work separately, heat bath counters, and output collisions. Pure `ttm` and `heat_ttm` SHC represent lattice transport only, without electronic heat flux.

For offline modal analysis, `python tools/interface_modal_power.py <dump> <reference.npz> <output> [--block-frames N]` projects a local atom dump onto external mass-weighted modes and reports residual modal power. Optional external fully expanded symmetric modal IFC3/IFC4 terms provide cubic/quartic contributions; residual power does not identify decay events or lifetimes.
