.. _kw_compute_hac:
.. index::
   single: compute_hac (keyword in run.in)

:attr:`compute_hac`
===================

This keyword can be used to calculate the heat current autocorrelation (:term:`HAC`) and running thermal conductivity (:term:`RTC`) using the :ref:`Green-Kubo method <green_kubo_method>`.
The results will be written to the :ref:`hac.out output file <hac_out>`.

Syntax
------
This keyword has 3 parameters::

  compute_hac <sampling_interval> <correlation_steps> <output_interval>

The first parameter is the sampling interval for the heat current data. 
The second parameter is the maximum correlations steps. 
The third parameter for is the output interval of the :term:`HAC` and :term:`RTC` data.

For long CUDA runs, HAC correlations use a double-precision FFT when at least
4096 frames and 1024 correlation steps are requested and sufficient bounded
workspace is available. Short series, HIP builds, limited memory and
``hac_terms on`` use direct correlation.
Both calculate the same correlations and retain the same output format.

Examples
--------

Example 1
^^^^^^^^^

.. code::

   time_step 1
   compute_hac 10 100000 1
   run 10000000

This means that

* You want to calculate the thermal conductivity using the :ref:`Green-Kubo method <green_kubo_method>` (the :term:`EMD` method) in this run, which contains 10 million steps with a time step of 1 fs.
* The heat current data will be recorded every 10 steps.
  Therefore, there will be 1 million heat current data in each direction.
* The maximum number of correlation steps is :math:`10^5`, which is one tenth of the number of heat current data.
  This is a very sound choice.
  The maximum correlation time will be :math:`10^5 \times 10=10^6` time steps, i.e., 1 ns.
* The :term:`HAC`/:term:`RTC` data will not be averaged before outputting, generating :math:`10^5` rows of data in the output file.

Example 2
^^^^^^^^^

.. code::

   compute_hac 10 100000 10

This is similar to the above example but with one exception:
The :term:`HAC`/:term:`RTC` data will be averaged for every 10 data before outputting, generating :math:`10^4` rows of data in the output file.

Separate heat currents in NVE batches
-------------------------------------

.. code::

   nve_batch 4 restarts 300 wpe
   potential nep.txt
   time_step 0.2
   ensemble nve
   compute_hac 5 40000 10
   hac_terms on
   run 1000000

``hac_terms`` is optional and defaults to ``off``. It is available with ``nve_batch`` for both ``wpe`` and ``native``.
Each completed batch writes one additional ``hac_terms_*.out`` per real trajectory, keeping the usual 11-column files unchanged.
The header records the reference temperature (K), volume (angstrom cubed),
raw sampling interval in ps (``sample_dt_ps``), and original lag count (``n_lags``).
The 18 columns after time contain ``KK UU WW KU KW UW`` in that order, each
with x, y and z components in :math:`\mathrm{eV}^3/\mathrm{amu}`.
No conductivity is written to this file.

* For an output interval of 1 or a single lag, version 1 stores every
  sample starting at zero. Older version 1 files also use this convention,
  regardless of the original output interval.
* For an output interval :math:`m>1` and at least two lags, version 2
  groups consecutive **integration intervals** into windows. Each row
  gives the right endpoint :math:`b\Delta t` and, for each component,
  the trapezoidal mean over :math:`w=b-a` intervals,

  .. math::

     \bar C_{a,b} = \frac{C_a/2+\sum_{i=a+1}^{b-1} C_i+C_b/2}{w}.

  Start at :math:`a=0` and reuse each right endpoint as the next left
  endpoint. The header gives ``integration trapezoid_mean``,
  ``time_axis right_edge``, ``window_intervals``, ``n_windows`` and
  ``last_window_intervals``. The example above gives 4000 windows,
  with 9 intervals in the final window. The first output time is 0.01 ps
  and the last is 39.999 ps.

  Accumulate :math:`w\Delta t\,\bar C_{a,b}` from the first row onward.
  This recovers the full-resolution trapezoidal integral at each right
  endpoint up to roundoff. Applying a second trapezoidal rule to these
  means would give incorrect weights. A time cutoff retains complete
  windows only. Statistics over the saved endpoints can differ from
  averages over all raw lags. Use interval 1 for the original waveform.

K and U are the sums of atomic velocity times kinetic and potential energy, respectively.
W is the usual virial heat current with the in-plane and out-of-plane parts combined.
For each direction a cross term includes both time orders, e.g.
:math:`KU(t)=\langle K(0)U(t)\rangle+\langle U(0)K(t)\rangle`.
Summing the six columns for one direction gives the autocorrelation of the corresponding component of K + U + W.
These are raw currents. Check the center-of-mass velocity of each restart before interpreting convective contributions.

Run ``tools/Analysis_and_Processing/thermal_transport/hac_terms_wpe.py`` from a directory
containing one ensemble of ``hac_terms_*.out`` files. The script integrates each trajectory
with its own reference temperature and volume before averaging. It requires NumPy and Matplotlib.
