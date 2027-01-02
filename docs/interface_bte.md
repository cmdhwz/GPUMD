# One-dimensional linearized phonon BTE

`tools/interface_bte.py` provides a NumPy API. Supply independent physical inputs; it does not generate experimental data or derive scattering from an IFC file. SI units are required: modal volumetric heat capacities `C` in J m⁻³ K⁻¹, signed normal velocities `v` in m s⁻¹, layer thickness in m, collision matrices in s⁻¹, angular frequency in rad s⁻¹, and areal conductances in W m⁻² K⁻¹. The sum of each layer's equilibrium directional energy flux must vanish.

`layer(C, v, L3, L4, length, cells, lambda4=1)` validates real symmetric positive semidefinite L3 and L4 separately, each with null vector sqrt(C). The evolved variable is modal energy density `e`; the collision term is `sqrt(C) (L3 + lambda4 L4) e/sqrt(C)`. `lambda4` lies in [0,1]. Collision matrices and mode populations must be chosen consistently with the same discretization and equilibrium. A zero normal velocity is unsupported.

Here `lambda4` scales the supplied collision operator directly. `GPUMD_FCP_LAMBDA4` scales the fourth-order force constants. Using the same numerical value in both models requires a separately justified mapping.

At each interface, `interface(left, right, S)` takes a nonnegative map from incident energy fluxes to outgoing energy fluxes. Columns are left positive-velocity modes then right negative-velocity modes. Rows are left negative then right positive. Every column must sum to one and the map must preserve the equilibrium flux vector. Different mode counts are permitted. Internal surfaces use this map without adding separate interface resistance.

`forward(layers, maps, omega, top_temperature, bottom_temperature)` uses `exp(+i omega t)`, conservative midpoint (diamond-difference) finite volumes and a block-tridiagonal solve. Each cell solves its outgoing face energy using collision and storage at the mean of its incoming and outgoing face energies; the returned cell energy is that mean, while boundary flux uses the outgoing face values. Fixed reservoirs absorb incident flux and emit their equilibrium distribution at the specified complex temperature. It returns the modal energies in each cell and the signed heat flux at each exterior boundary; positive flux points from top to bottom. Diamond differencing can produce spatial oscillations or negative modal populations when attenuation is underresolved; refine the grid and verify convergence and physically meaningful fields, especially for strongly scattering layers. `dc_resistance(layers, maps)` returns total reservoir-to-reservoir resistance and the sum of thickness/bulk conductivity, including the bulk nullspace check; their difference includes boundary and interface effects and discretization error. Ballistic null modes carrying heat give infinite bulk conductivity. Neither quantity is an interface resistance by itself.

`response(layers, maps, omega, heat_capacity, G=None)` computes surface temperature per unit oscillatory heat flux with an ideal absorbing/emitting top transducer and isothermal bottom. Its areal heat capacity is in J m⁻² K⁻¹. Optional `G` is a **series transducer/stack contact conductance**, applied as `Y/(1 + Y/G)` to the stack admittance. `None` means ideal contact; zero means thermally disconnected. This is a lumped contact, not a mode-resolved interface map. The response has units m² K W⁻¹. `fourier_response` evaluates the corresponding multilayer Fourier model with an isothermal bottom; its layer tuples are `(thickness, conductivity, volumetric heat capacity)`. `fit_conductivity(frequencies, observed, layers, target, bounds)` fits the conductivity of the zero-based target layer while keeping all other layers fixed, minimizing weighted squared complex mismatch over a positive conductivity range. `harmonic_sum` evaluates a weighted sum for explicitly supplied angular frequencies and complex pump/probe weights.

Example (two equal counterpropagating modes):

```python
import numpy as np
from interface_bte import layer, forward, dc_resistance, response
L3 = 1e11*np.array([[1., -1.], [-1., 1.]])
film = layer([5e5, 5e5], [3000., -3000.], L3, np.zeros((2, 2)), 1e-7, 100)
energy, top_flux, bottom_flux = forward([film], [])
total_R, bulk_R = dc_resistance([film], [])
surface_Z = response([film], [], 2*np.pi*1e7, heat_capacity=100.)
```

This is a one-dimensional linear response model, not a full TDTR instrument model: lateral spreading, optical absorption, thermoreflectance, microscopic transducer nonequilibrium, and experimental calibration require external treatment. Explicit harmonic weights do not by themselves reproduce an experiment. Compare calculated responses with actual user-supplied data only.
