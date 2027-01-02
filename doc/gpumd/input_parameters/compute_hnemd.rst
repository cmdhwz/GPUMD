.. _kw_compute_hnemd:
.. index::
   single: compute_hnemd (keyword in run.in)

:attr:`compute_hnemd`
=====================

This keyword is used to calculate the thermal conductivity using the :ref:`homogeneous non-equilibrium molecular dynamics <hnemd>` (:term:`HNEMD`) method [Fan2019]_.
The results of a single trajectory are written to the :ref:`kappa.out output file <kappa_out>`.
The external driving force is active from the initial velocity-Verlet half-step.

In ``hnemd_batch restart.xyz native``, ordinary DeePMD-enabled GPUMD accepts
``potential dp_settings.txt model.pt2`` and ``dp_batch on|off``. It evaluates
the three driven trajectories with the selected force mode. Their existing
directional ``kappa_*.out`` and optional ``shc_*.out`` formats apply.
See :ref:`kw_pimd_batch` for model requirements.

Syntax
------

.. code::

   compute_hnemd <output_interval> <Fe_x> <Fe_y> <Fe_z>

The first parameter is the output interval.

The next three parameters are the :math:`x`, :math:`y`, and :math:`z` components of the external driving force :math:`\boldsymbol{F}_e` in units of Å\ :sup:`-1`.

Usually, there should be only one nonzero component of :math:`\boldsymbol{F}_e`.
According to Eq. (8) of [Fan2019]_:

* Using a nonzero :math:`x` component of :math:`\boldsymbol{F}_e`, one can obtain the :math:`xx`, :math:`yx` and :math:`zx` components of the thermal conductivity tensor.
* Using a nonzero :math:`y` component of :math:`\boldsymbol{F}_e`, one can obtain the :math:`xy`, :math:`yy` and :math:`zy` components of the thermal conductivity tensor.
* Using a nonzero :math:`z` component of :math:`\boldsymbol{F}_e`, one can obtain the :math:`xz`, :math:`yz` and :math:`zz` components of the thermal conductivity tensor.

.. _hnemd_batch_single:

One driven trajectory per structure
-----------------------------------

Use ``hnemd_batch <maximum_structures> <source> single [wpe|native]`` as the
first command. Each case runs its own Langevin equilibration and starts one
driven trajectory from its final positions and velocities. Omitting
``single`` retains the three-direction mode.

For example, place a ``model.xyz`` in each of ``sample_1``, ``sample_2`` and
``sample_3`` and run the following input with a WPE build.

.. code::

   hnemd_batch 16 . single wpe
   potential nep.txt
   velocity 300 seed 123456
   time_step 0.2
   ensemble nvt_lan 300 300 100
   batch_temperature sample_2 270 300
   batch_nvt sample_3 60000 100
   dump_thermo 500
   run 50000

   ensemble nvt_nhc 300 300 100
   compute_hnemd 1000 0 0 0.001
   compute_shc 10 1000 2 800 750
   batch_hnemd sample_2 500 0.0005 0 0
   batch_shc sample_2 5 500 0 800 750
   batch_shc sample_3 off
   run 500000

The default field drives samples 1 and 3 along z. Sample 2 uses an x field
and writes every 500 steps. Only sample 3 skips SHC. Each case writes its
own files. Existing conductivity and SHC files are appended to on reruns.

* Before the first ``run``, ``batch_temperature <case> <start_K> <end_K>``
  overrides the warmup temperatures. ``batch_nvt <case> <steps> <tau>``
  overrides its length and Langevin coupling time in steps. Different
  lengths or coupling times run in separate warmup groups. Compatible
  cases rejoin the same production batch on the GPU. With a fixed seed,
  the case directory name determines the random stream, independent of
  batch width. Multiframe inputs use names such as ``frame_000001``.
* Between runs, ``batch_hnemd <case> <interval> <Fx> <Fy> <Fz>`` overrides
  the required ``compute_hnemd`` default. Exactly one field component must
  be nonzero. Heat current is accumulated every step. Each full window
  uses that case's volume, field magnitude and the shared production
  temperature. A negative field retains the sign of the measured response.
* ``batch_shc <case> <interval> <Nc> <direction> <num_omega> <max_omega>``
  can also enable SHC when no global ``compute_shc`` is present.
  ``batch_shc <case> off`` disables it. SHC measures the whole case.
  Directions 0, 1 and 2 select x, y and z independently of the driving axis.
  The suffix of both output files identifies the drive. Read the measurement
  direction from the SHC header. The angular frequency unit is rad/ps.

Ordinary and batch HNEMD buffer complete conductivity windows on the
GPU and append them to disk at the end of the run. The output buffer is
limited to 64 MiB. Longer runs are written in chunks as needed. Each batch
case retains its own interval and step numbers. Incomplete final windows
are discarded. An interrupted run can lose buffered rows.

For the default z case above, take column 5 of ``sample_1/kappa_z.out``
for the zz response. Sampling every 10 steps at 0.2 fs gives 0.002 ps
between frames. With 1000 correlation points the longest lag is 1.998 ps.
Each SHC block contains 1999 correlation rows and 800 frequency rows.
GPUMD checks the available frame count before warmup and warns when
the requested maximum angular frequency exceeds the Nyquist limit.

Native single-direction batches can combine structures with different atom counts
and cells. Optional ``compute_proton_hopping`` writes separate files per case.
Warmup starts from supplied velocities and evolves them with Langevin dynamics.
Mixed batches can be slower than separate runs grouped by atom count.

All cases share the potential, production step count, time step and NHC
settings. Each has its own thermostat chain. WPE accepts up to 128 real
single-direction trajectories per queue. Explicit ``wpe`` groups compatible
cells, periodic boundaries, atom counts and ordered species. For ordinary NEP,
padding has no thermostat or output. qNEP evaluates each real trajectory
sequentially with a separate WPE instance, including the NVT warmup queue.
For plain ``nep4_charge1`` and ``nep4_charge2``, setting
``GPUMD_WPE_QNEP_QUEUE=1`` opts compatible NVT warmup and HNEMD production batches into a
shared WPE force queue. A modern WPE library with qNEP queue support is
required; older builds without that support reject it. Odd counts use a padding lane without a
thermostat or output.
Use ``native`` for a mixed batch without this
queue restriction.

Restart replicas
----------------

To start three driven directions directly from each saved state, use::

   hnemd_batch 3 restart_backups replicas native
   potential nep.txt
   time_step 0.1
   ensemble nvt_nhc 300 300 100
   compute_hnemd 10 0.0001 0 0
   run 1000

The first command selects all ``.xyz`` files in the directory in sorted
order. Every file must contain velocities; no equilibration is performed.
The count limits the number of restart states per wave, each producing three
trajectories. Use ``wpe`` instead of ``native`` to select WPE, whose queue
limit also applies. Files are grouped by matching atom count, cell, PBC,
ordered species, masses, charges and group labels. For ``a.xyz`` the results
are ``restart_backups/a/kappa_x.out``, ``kappa_y.out`` and ``kappa_z.out``;
SHC and current-term files use the same directory. Existing files with these
names are appended to on reruns.

Native multi-structure warmup batches are also grouped by atom count, cell
and PBC before waves are formed. Species order does not restrict native
warmup groups. Explicit WPE batches retain ordered-species grouping.

Full energy current and separate responses
------------------------------------------

Add ``hnemd_terms on`` to the driven run to couple the field to kinetic
convection K, potential convection U and virial transfer W together.
Omitting the keyword or using ``hnemd_terms off`` keeps the original
virial-only drive. The option resets after each run.

.. code::

   ensemble nvt_nhc 300 300 100
   compute_hnemd 1000 0 0 0.001
   hnemd_terms on
   run 500000

This example applies to an ordinary run or a ``single`` batch. Use
``compute_hnemd 1000 0.001 0 0`` for the three-direction batch modes.
Each trajectory uses its own mass sum, field, volume and averaging interval.
Use constant-temperature NHC, a fixed time step and one field axis per trajectory.

The thermal field follows the heat-driving branch of ``compute_hnemdec 0``.
The per-atom tensor is the virial plus the identity times the sum of kinetic
and potential energy. The mass-weighted correction removes net driving
force independently in each trajectory. The first half-step uses this drive.

The usual five-column files still report W, now measured under the full
drive. Each complete output window also appends one row to
``kappa_terms.out`` or ``kappa_terms_x.out``, ``kappa_terms_y.out``,
``kappa_terms_z.out`` in the trajectory directory. Use separate directories
for different drive definitions. The 13 columns are the final step of the
window, followed by x, y and z for each of K, U, W and their sum in W/(m K).
The comment header identifies the field axis and strength, output interval in
steps, production time step in fs, temperature, volume and driving mode.
Multiply the step column by the time step in fs and divide by 1000 for ps.
Each response uses the signed field component. For z driving the longitudinal
responses are columns 4, 7, 10 and 13. These are responses to one common
field. They do not resolve individual Green-Kubo pair correlations.
``compute_shc`` still samples the virial part only.

Check center-of-mass drift and linear response before interpreting results.
For mixtures with mass transport, the sum gives the energy-current response.
Obtaining thermal conductivity at zero diffusion flux requires the coupled
Onsager coefficients (see ``compute_hnemdec``).

Examples
--------

Example 1
^^^^^^^^^

.. code::

   compute_hnemd 1000 0.00001 0 0

This means that

* you want to calculate the thermal conductivity using the :term:`HNEMD` method;
* the thermal conductivity will be averaged and output every 1000 steps (the heat current is sampled for every step);
* the external driving force is along the :math:`x` direction and has a magnitude of :math:`10^{-5}` Å\ :sup:`-1`. 

Note that one should control the temperature when using this keyword.
Otherwise, the system will be heated up by the external driving force.

**Important:**
For this purpose, the :ref:`Nose-Hoover chain thermostat <nose_hoover_chain_thermostat>` is recommended.
The :ref:`Langevin thermostat <langevin_thermostat>` cannot be used for this purpose because it will affect the dynamics of the system.

Example 2
^^^^^^^^^

.. code::

   compute_hnemd 1000 0 0.00001 0

This is similar to the above example, but the external driving force is applied along the :math:`y` direction.
