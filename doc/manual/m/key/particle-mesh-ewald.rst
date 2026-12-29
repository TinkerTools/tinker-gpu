Particle Mesh Ewald
===================

**EWALD-ALPHA [real]**

.. index:: EWALD-ALPHA

Sets the Ewald coefficient, in inverse Angstroms, for electrostatics,
polarization and dispersion, in place of the one found from *EWALD-EPS*. The
keywords *PEWALD-ALPHA* and *DEWALD-ALPHA* set the coefficient of polarization
and of dispersion alone, and take priority over *EWALD-ALPHA*.

**EWALD-EPS [real]**

.. index:: EWALD-EPS

Sets the tolerance :math:`\epsilon` used to find the Ewald coefficients
:math:`\alpha` from the real space cutoffs :math:`r_c`,

.. math::

   \mathrm{erfc}(\alpha r_c) / r_c = \epsilon.

The same tolerance is used for electrostatics, polarization and dispersion,
with the *EWALD-CUTOFF* for the first two and the *DEWALD-CUTOFF* for the last.
A smaller value gives a larger coefficient, which lowers the real space error
and needs a finer grid. The default value is 5.0D-6, chosen to balance the two
errors at the default *PME-DENSITY*. *EWALD-EPS 1.0D-8* with
*PME-DENSITY 1.2* gives the defaults used before these keywords, except that
the dispersion grid had 0.8 points per Angstrom, which *DPME-GRID* can set.

**PME-DENSITY [real]**

.. index:: PME-DENSITY

Sets the least number of PME grid points per Angstrom along each axis, for
electrostatics, polarization and dispersion. Each grid size is rounded up to an
allowed value, an even number with factors of only 2, 3 and 5. The default
value is 0.9, or 0.7 for a system without periodic boundaries. The keywords
*PME-GRID* and *DPME-GRID* set the grid sizes directly and take priority.
