.. _shc_out:
.. index::
   single: shc.out (output file)

``shc.out``
===========

This file contains the non-equilibrium virial-velocity correlation function :math:`K(t)` and the spectral heat current (:term:`SHC`) :math:`J_q(\omega)`, in a given direction, for a group of atoms, as defined in Eq. (18) and the left part of Eq. (20) of [Fan2019]_.
It is generated when invoking the :ref:`compute_shc keyword <kw_compute_shc>`.

File format
-----------

For each run, there are 3 columns and :attr:`2*Nc-1 + num_omega` rows.
Here, :attr:`Nc` is the number of correlation steps and :attr:`num_omega` is the number of frequency points.

In the first :attr:`2*Nc-1` rows:

* column 1: correlation time :math:`t` from negative to positive, in units of ps
* column 2: :math:`K^{\rm in}(t)` in units of Å eV/ps
* column 3: :math:`K^{\rm out}(t)` in units of Å eV/ps

:math:`K^{\rm in}(t) + K^{\rm out}(t) = K(t)` is exactly the expression in Eq. (18) of [Fan2019]_.
The in-out decomposition follows the definition in [Fan2017]_, which is useful for 2D materials but is not necessary for 3D materials.

In the next :attr:`num_omega` rows:

* column 1: angular frequency :math:`\omega` in units of THz
* column 2: :math:`J_q^{\rm in}(\omega)` in units of Å eV/ps/THz
* column 3: :math:`J_q^{\rm out}(\omega)` in units of Å eV/ps/THz
 
:math:`J_q^{\rm in}(\omega) + J_q^{\rm out}(\omega) = J_q(\omega)` is exactly the left expression in Eq. (20) of [Fan2019]_.

Only the potential part of the heat current has been included.

If :attr:`group_id` is -1, then the file follows the above rules and will contain :math:`K(t)` and :math:`J_q(\omega)` for each group id except for group id 0. And the contents of the :attr: 'group_id' are arranged from smallest to largest.

.. _hnemd_batch_shc_output:

Three-direction HNEMD batch
---------------------------

Add one whole-system ``compute_shc`` command to the production run, for example::

  hnemd_batch restart.xyz native
  potential nep_BaTiS3_iter03_new.txt
  time_step 1.0
  ensemble nvt_nhc 300 300 100
  compute_hnemd 1000 0.00005 0 0
  compute_shc 4 250 0 1000 150.0
  run 2000000

To equilibrate once before splitting into the three driven trajectories, use::

  potential nep_BaTiS3_iter03_new.txt
  time_step 1.0
  ensemble nvt_nhc 300 300 100
  dump_thermo 1000
  run 50000
  hnemd_batch current native
  ensemble nvt_nhc 300 300 100
  compute_hnemd 1000 0.00005 0 0
  compute_shc 4 250 0 1000 150.0
  run 2000000

The warmup reads ``model.xyz``. The three trajectories start from the same final positions, velocities,
cell, masses, species and charges in memory; their production thermostats are
initialized afresh. The potential, time step and kspace settings are inherited
from the warmup. HNEMD and SHC are active only during production. A warmup
accepts one NVT ensemble and one run, plus ``velocity``, ``dump_thermo`` and
``dump_restart``. The original single-stage ``hnemd_batch restart.xyz`` form
continues to read its specified restart file.

With the WPE backend, put ``wpe_batch_check_interval 100000`` before the
production ``run`` to set the interval in batch force evaluations. The
default is 100,000. A positive value checks the first evaluation and each
multiple of the interval. Set ``wpe_batch_check_interval 0`` to skip all
single-trajectory reference evaluations, including the startup check. The
keyword overrides ``GPUMD_WPE_BATCH_CHECK_INTERVAL``. Production forces and
SHC sampling are independent of this setting.

In batch mode the direction argument is 0. Each trajectory measures the
response parallel to its own applied field. At the end of the run the x, y
and z trajectories append their respective blocks to ``shc_x.out``,
``shc_y.out`` and ``shc_z.out`` in the working directory. Each block has the
three columns described above. The time and frequency sections both have
three columns, so split them by row count after reading the comment header.

In this example the first 499 numeric rows give the windowed correlation
at intervals of 0.004 ps from -0.996 to +0.996 ps (zero is row 250).
The next 1000 numeric rows give the spectral heat current at angular
frequencies from 0.15 to 150 rad/ps. Divide angular frequency by
:math:`2\pi` for ordinary frequency in THz. Add columns 2 and 3 for the
total response, including for the z trajectory. The frequency-domain
values still require volume, temperature, field and unit normalization to
obtain spectral thermal conductivity.
