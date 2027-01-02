.. _kw_compute_proton_ring:

:attr:`compute_proton_ring`
===========================

Observe fixed O--H--O and O--H--Cl channels during PIMD, RPMD or TRPMD.
The observer reads bead positions without modifying the trajectory.
NetCDF4 support is required.

Syntax
------

::

  compute_proton_ring <sample_steps> [pairs <filename>] [delta_A <angstrom>] [hold_fs <fs>] [block_ps <ps>] [examples <0..32>]

The sampling interval is a positive integer. The default threshold is 0.10 Å
and the default hold time is 1 fs. Blocks default to 5 ps and the observer
retains at most 32 examples per outcome; `examples 0` disables clips. Options apply to the current run::

  compute_proton_ring 1 pairs proton_pairs.dat delta_A 0.10 hold_fs 1.0

In `pimd_batch`, put the command between the ensemble and `run`. A pair
filename is relative to each case directory. Each case has a separate file,
`proton_s0001.nc`, `proton_s0002.nc`, etc., using the one-based segment
index. Existing output is not overwritten. Without a pair file the observer
selects two nearby oxygens per H and rejects ambiguous or duplicate pairs.
Chlorine-containing structures require a calibrated pair file.

Pair files
----------

The standalone tool can propose a fixed-pair table from an extended XYZ file::

  python tools/proton_ring.py prepare model.xyz proton_pairs.dat --ohcl 2.4 4.0 0.8 120 0.02 --contact 2.0 2.3 120

The five bounds are endpoint distance minimum and maximum, maximum perpendicular
distance, minimum angle, and candidate-score separation. Distances are in Å,
angles in degrees. The O--H--Cl values above illustrate syntax and must be
calibrated for the actual system and pressure. Existing files are not overwritten.
The optional contact values are H--Cl entry and exit distances in Å and minimum
O--H--Cl angle in degrees. Entry must be below exit; omit the option to disable
contact events.

IDs are zero-based. Each H must have one row. The first endpoint is oxygen
and the second oxygen or chlorine. Unresolved rows retain their reason::

  proton_pairs_v1
  geom OHO 2.2 2.65 0.8 120 0.02
  geom OHCl 2.4 4.0 0.8 120 0.02
  contact OHCl 2.0 2.3 120
  1 0 2
  4 -1 -1 ambiguous

Reasons are `ambiguous`, `conflict`, and `missing`. Alternative receivers
are checked initially and approximately every 100 fs. Shorter changes between
checks can be missed.

Output and continuation
-----------------------

The compressed NetCDF file contains per-pair identities, centroid and bead delta
histograms, valid/invalid counts, all-bead geometry coverage, geometry moments,
and an O--H--Cl distance joint histogram. RPMD/TRPMD additionally record O--H--O
attempts, including success, return, interruption, run-end censoring and
observation gaps. The centroid coordinate and bead distribution are distinct.
Contact outcomes 7, 8 and 9 denote normal exit, invalid geometry interruption,
and run-end censoring. Event rows also include nearest Na and Cl IDs and
centroid minimum-image distances; missing ions use -1 and NaN, and the channel's
own Cl is excluded. With contact tracking, ``event_contact_min_distance`` (Å)
and ``event_contact_min_step`` give the closest valid H--Cl approach before
exit or interruption. Non-contact rows use NaN and -1.

Block ranges contain first and last sampled steps. `block_valid_steps` is the
sum of valid observed time steps by channel; block joint centroid and bead
arrays contain raw delta--endpoint-distance counts, with underflow and overflow
bins. Delta has 200 interior bins over [-2, 2) Å and distance has 100 over
[0, 5) Å. These counts and exposure are distinct denominators.

Examples are selected deterministically in success, return and contact strata.
They cover up to 5 fs on each side of the end event and retain valid masks and
ordered bead deltas quantized at 0.001 Å. The reserved -32768 value denotes
missing or out-of-range data; per-frame overflow counts report out-of-range
values. `clip_seen` gives the total candidates for each stratum. Use
`clip_step` for exact step numbers; truncated or invalid frames are marked.

Summarize the file with::

  python tools/proton_ring.py summary proton_s0001.nc > proton_summary.json

PIMD output contains equilibrium statistics without dynamical rates. O--H--Cl
has geometric distributions without assuming a second well. A delocalized
ring-polymer configuration is a geometric diagnostic and does not establish a
quantum tunneling probability. Check sampling and threshold sensitivity.

For `pimd_batch` continuation, preserve the NetCDF file and its matching
`proton_sNNNN.nc.state.<step>` sidecar with the corresponding
`restart_beads.xyz` or `restart_beads.cdf`. Inconsistent output and checkpoint metadata are rejected.
An earlier backup requires its matching observer data. A single-trajectory
restart begins a new statistics file.

The summary reads older files without block exposure or clips and marks their
block exposure unavailable. Ion-field decomposition and arbitrary offline
reclassification are not implemented. Main histograms require valid centroid
geometry, and alternative-receiver checks are periodic.
