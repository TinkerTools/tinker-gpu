Free Energy Calculations
========================

The keywords listed here are those that Tinker 8 does not have. *LAMBDA-MODE*,
*LAMBDA-DERIV2* and *ELE-LAMBDA* are described in the keyword list of the Tinker
manual. These others that this page names are not, although Tinker 8 reads them:

- *POL-DUALTOPO* computes the polarization as a mix of two end states, without
  and with the ligand, instead of scaling the ligand by lambda.
- *POL-DUALTOPO-EXP* [integer] sets *n* in the weight of the second state, which
  is the polarization lambda to the power *n*. The default is 1.
- *POL-LAMBDA* [real] sets the polarization lambda, as *ELE-LAMBDA* sets that of
  the multipoles.
- *ELE-LMDA-MAP* and *POL-LMDA-MAP* name the function that gives these two from
  the main lambda.

**ELE-DUALTOPO** |not8|

.. index:: ELE-DUALTOPO

Insists on the dual topology electrostatics described with *ELE-SINGLETOPO*,
which is the default where it is available: where lambda moves the electrostatics
and it is not available, the program stops with a message. The two keywords
exclude each other.

**ELE-SINGLETOPO** |not8|

.. index:: ELE-SINGLETOPO

Scales the multipoles of the ligand by lambda in a run that has its polarization
in dual topology, as Tinker 8 does and as Tinker9 did before this keyword. It has
no effect with single topology polarization, where the multipoles are always
scaled.

Dual topology polarization comes with *LAMBDA-MODE OST*, *LAMBDA-DERIV2* and
*POL-DUALTOPO*. By default the permanent electrostatics then mixes the same two
end states at the same weight, *E* = (1-*w*) *E*\ :sub:`0` + *w* *E*\ :sub:`1`,
where state 0 has no electrostatics on the ligand, state 1 has all of it, and *w*
is the weight set by *POL-LMDA-MAP* and *POL-DUALTOPO-EXP*. One kernel does the
permanent electrostatics and the polarization of each end state, which is faster.
The output has a "Multipole Topology" line that says Dual.

The free energy between the end states is the same either way, but the path
between them is not: an interaction within the ligand goes as *w* rather than as
the square of lambda. Runs of the two kinds must not be combined, whether as
windows of one calculation or as the bias history that a run continues. **To
continue an OST, ABF or metadynamics history with dual topology polarization
made before this was the default, or to compare energies between the end states
with Tinker 8, use ELE-SINGLETOPO.**

Dual topology electrostatics needs the multipoles and the polarization, and the
same map and range for the electrostatic and the polarization lambda. Where no
map sets these two and *ELE-LAMBDA* and *POL-LAMBDA* are equal, it is available
with *ELE-DUALTOPO* but not the default. It is not available with charge
penetration (HIPPO and AMOEBA+), charge flux, partial charges or bond dipoles.
Such runs scale the multipoles without the keyword.
