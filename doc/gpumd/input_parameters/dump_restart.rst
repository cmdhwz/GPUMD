.. _kw_dump_restart:
.. index::
   single: dump_restart (keyword in run.in)

:attr:`dump_restart`
====================

Write a restart file.

Syntax
------

Specify the output interval in steps and optionally a directory for numbered backups::

  dump_restart <interval> [directory]

Example
-------

To update the restart file every 100000 steps for a run, one can add::

  dump_restart 100000

before the :ref:`run keyword <kw_run>`.


Caveats
-------
This keyword is not propagating.
That means, its effect will not be passed from one run to the next.

An optional single directory name enables numbered backups, for example::

  dump_restart 100000 restart_backups

Each output is saved as ``restart_backups/restart_step_XXXXXXXXXX.xyz`` and
also copied to ``restart.xyz``. Step numbers restart from one in each run;
reusing a directory may overwrite files with matching names.
