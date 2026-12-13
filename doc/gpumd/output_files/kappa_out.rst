.. _kappa_out:
.. index::
   single: kappa.out (output file)

``kappa.out``
=============

This file contains some components of the running thermal conductivity (:term:`RTC`) tensor from the homogeneous nonequilibrium molecular dynamics (:term:`HNEMD`) method.
It is generated when invoking the :ref:`compute_hnemd keyword <kw_compute_hnemd>`.

File format
-----------
With a field along :math:`\mu`, the first tensor index denotes the heat-current response and the second the applied field:
  
* column 1: :math:`\kappa_{x\mu}^{\text{in}}(t)` (in units of W/mK)
* column 2: :math:`\kappa_{x\mu}^{\text{out}}(t)` (in units of W/mK)
* column 3: :math:`\kappa_{y\mu}^{\text{in}}(t)` (in units of W/mK)
* column 4: :math:`\kappa_{y\mu}^{\text{out}}(t)` (in units of W/mK)
* column 5: :math:`\kappa_{z\mu}^{\text{tot}}(t)` (in units of W/mK)

Both :math:`\kappa_{x\mu}(t)` and :math:`\kappa_{y\mu}(t)` have been decomposed into contributions from in-plane (hence superscript in) and out-of-plane (hence superscript out) vibrational modes, as described in [Fan2019]_.
This decomposition is useful for 2D (or layered) materials but is not necessary for 3D materials.
For 3D materials, one can sum up some columns to get the conventional data.
That is:

.. math::
   
   \kappa_{x\mu}^{\text{tot}}(t) &= \kappa_{x\mu}^{\text{in}}(t) + \kappa_{x\mu}^{\text{out}}(t) \\
   \kappa_{y\mu}^{\text{tot}}(t) &= \kappa_{y\mu}^{\text{in}}(t) + \kappa_{y\mu}^{\text{out}}(t).

Only the potential part of the heat current has been considered.
To simulation systems in which the convective heat current is important, one would have to modify the source code.

Three-direction HNEMD batch output
----------------------------------

With ``hnemd_batch <restart.xyz> [wpe|native]`` and
``compute_hnemd M F 0 0``, the three trajectories use the same positive field
magnitude along x, y and z, respectively. Each appends five whitespace-separated
numbers per complete window to its own file in the working directory.
The filename identifies the applied field. The columns identify the measured
heat-current response. All five values are in W/(m K).

Multi-structure ``hnemd_batch <maximum_structures> <source>`` uses the same
column definitions and writes the three direction files into each case directory.
In :ref:`single-direction mode <hnemd_batch_single>` each case writes only
the file corresponding to its applied field axis.

.. list-table::
   :header-rows: 1

   * - File
     - Field
     - Columns 1 + 2 (x response)
     - Columns 3 + 4 (y response)
     - Column 5 (z response)
   * - ``kappa_x.out``
     - +x
     - xx
     - yx
     - zx
   * - ``kappa_y.out``
     - +y
     - xy
     - yy
     - zy
   * - ``kappa_z.out``
     - +z
     - xz
     - yz
     - zz

The table uses response index first and field index second. The two terms for
each x or y response use the in-plane and out-of-plane split described above.
For a three-dimensional orientational average, take (xx + yy + zz) / 3.

Rows have no header, time column or segment separator. Within each run,
row ``r`` (starting at 1) averages steps ``(r-1)*M+1`` through ``r*M``;
the window ends at ``r*M*time_step/1000`` ps for a time step in fs.
Trailing steps that do not complete a window produce no row. To obtain a
steady-state estimate, average the desired complete windows after equilibration.
