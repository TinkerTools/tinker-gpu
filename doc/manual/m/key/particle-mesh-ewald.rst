Particle Mesh Ewald
===================

**EWALD-ALPHA [real]**

.. index:: EWALD-ALPHA

Sets the Ewald coefficient, in inverse Angstroms, for electrostatics,
polarization and dispersion, in place of the one found from *EWALD-EPS*. The
keywords *PEWALD-ALPHA* and *DEWALD-ALPHA* set the coefficient of polarization
and of dispersion alone, and take priority over *EWALD-ALPHA*. *EWALD-ALPHA* and
*PEWALD-ALPHA* select *EWALD-SPLIT GAUSSIAN* for electrostatics and
polarization, and *EWALD-ALPHA* and *DEWALD-ALPHA* for dispersion.

**EWALD-EPS [real]**

.. index:: EWALD-EPS

Sets the accuracy of the Ewald sums. The default value is 5.0D-6.

With *EWALD-SPLIT PROLATE*, it sets the PME grid and the number of grid points
that each atom is spread over, the fastest that reach this accuracy. The default
stands for a relative force error of 2.4D-4 in water, and the error is
proportional to *EWALD-EPS*. The grid has at least 4 points per cutoff, however,
for the energy to be within 3.5D-5 kcal/mol per atom, which makes the force error
of the default about 1.2D-4. For a small value the cutoff is made longer, up to 7
Angstroms, where that is faster than a finer grid. A coarse *PME-GRID*, a low
*PME-DENSITY* or a small *PME-ORDER* in the key file also make it longer, up to 12
Angstroms or half of the box. An *EWALD-CUTOFF* or *CUTOFF* in the key file stays
as it is. The smallest value is 2.3D-9
with this cutoff, and larger with a shorter *EWALD-CUTOFF* or a small *PME-ORDER*
in the key file. A smaller one is raised to it, with a message. In mixed
precision, rounding errors take over from about 1.0D-7. *PME-GRID* and
*PME-DENSITY* take priority. For dispersion, the default stands for a relative
force error of 2.0D-4, that of the Gaussian, the smallest value is 8.6D-8 with a
cutoff of 6.3 Angstroms, and *DPME-GRID* and *PME-DENSITY* take priority.

With *EWALD-SPLIT GAUSSIAN*, it is the tolerance :math:`\epsilon` used to find
the Ewald coefficients :math:`\alpha` from the real space cutoffs :math:`r_c`,

.. math::

   \mathrm{erfc}(\alpha r_c) / r_c = \epsilon,

with the *EWALD-CUTOFF* for electrostatics and polarization and the
*DEWALD-CUTOFF* for dispersion. A smaller value gives a larger coefficient,
which lowers the real space error and needs a finer grid. The default balances
the two errors at the default *PME-DENSITY*. *EWALD-EPS 1.0D-8* with
*PME-DENSITY 1.2* gives the defaults used before these keywords, except that
the dispersion grid had 0.8 points per Angstrom, which *DPME-GRID* can set.

**EWALD-SPLIT [PROLATE / GAUSSIAN]**

.. index:: EWALD-SPLIT

Selects the function that divides the electrostatics, polarization and
dispersion between real and reciprocal space.

*PROLATE*, the default of the CUDA kernels, uses prolate spheroidal wave
functions for the split and for spreading the charges and multipoles over the
grid, after the ESP method (fast Ewald summation with prolates) :cite:`esp-pme`
and its implementation in `OpenMM-ESP
<https://github.com/LiangJiuyang/OpenMM-ESP>`_. They reach the same accuracy as
the Gaussian with a shorter cutoff and a coarser grid. Unless the key file sets
*EWALD-CUTOFF* or *CUTOFF*, the cutoff is 6.3 Angstroms, or the cutoff of the
repulsion, exchange polarization and charge transfer if that is longer. Partial
charges with a Lennard-Jones term use the *VDW-CUTOFF*, up to 12 Angstroms. Pairs of
charges, multipoles, induced dipoles and dispersion with a scale factor are
corrected for at any distance; with the Gaussian, only within the cutoff.
The self energy is that of the mesh in the current box. The virial leaves out its
small change with the box. *EWALD-EPS* sets the
grid unless the key file has *PME-GRID* or *PME-DENSITY*. There must be 3 to 16
grid points per cutoff, and at least 12 along each axis. The keyword *VERBOSE*
prints the cutoff, the grid and the window in use.

Dispersion with *DEWALD* has the same kind of split, with B-splines to spread the
sites over its grid. Unless the key file sets *DEWALD-CUTOFF* or *CUTOFF*, it
takes the cutoff of the multipoles, and then its pairs from their neighbor list,
or 6.3 Angstroms without them. It uses the Gaussian with *EWALD-ALPHA* or
*DEWALD-ALPHA*, with fewer than 3 grid points per cutoff, and for the tail of a
buffered 14-7 term.

*GAUSSIAN* is the usual Ewald sum with B-splines, as in Tinker. It is used
without a message where prolates are not available: in the OpenACC kernels, with
*EWALD-ALPHA* or *PEWALD-ALPHA*, and with too coarse or too fine a grid. If the
key file has *EWALD-SPLIT PROLATE*, these cases stop with an error, except for
dispersion, whose settings are printed with *VERBOSE*.

**PME-ORDER [integer]**

.. index:: PME-ORDER

Sets the number of PME grid points along each axis that each atom is spread
over.

With *EWALD-SPLIT PROLATE*, it is 4 to 8; by default *EWALD-EPS* chooses 6 to 8.
More points allow a coarser grid and take more time per atom. With 5 points, the
energy is off by up to 2D-4 kcal/mol per atom, and with 4 points the total energy
also drifts at constant energy, more than 10 times faster than with the others.
As many key files have an order of 4 or 5 for the B-splines, these two are used
only if the key file also has *EWALD-SPLIT PROLATE*, and ignored without it.
*PPME-ORDER* is always ignored.

With *EWALD-SPLIT GAUSSIAN*, it is the order of the B-splines of the charges and
multipoles: 4 to 8 for partial charges, and 5 to 8 for multipoles. The default
value is 5. *PPME-ORDER* sets the order for polarization, 5 to 8 with a default
of 5.

*DPME-ORDER* sets the order of the B-splines for dispersion, 4 to 8, with either
split. The default is 4 with the Gaussian, and with *EWALD-SPLIT PROLATE*
*EWALD-EPS* chooses 4 to 6. An order above the default is worth its time
only on a grid fine enough for errors far below those of the default settings.

**PME-DENSITY [real]**

.. index:: PME-DENSITY

Sets the least number of PME grid points per Angstrom along each axis, for
electrostatics, polarization and dispersion. Each grid size is rounded up to an
allowed value, an even number with factors of only 2, 3 and 5. The default
value is 0.9, or 0.7 for a system without periodic boundaries; with
*EWALD-SPLIT PROLATE*, *EWALD-EPS* sets the default grid instead, and a density
in the key file is lowered to the one that gives the smallest error within reach
of the cutoff and the window, except for dispersion. The keywords *PME-GRID* and
*DPME-GRID* set the grid sizes directly and take priority.
