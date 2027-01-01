#pragma once
#include "tool/rcman.h"

namespace tinker {
/// \ingroup mdintg
/// Whether the run hops waters (WATER-MC-TRIAL).
bool waterMcOn();

/// \ingroup mdintg
/// Reads the keywords and finds the waters, the ligand and the site.
void waterMcMech();

/// \ingroup mdintg
void waterMcData(RcOp);

/// \ingroup mdintg
/// Checks that the run can hop waters, and opens the log of the hops.
void waterMcCheck();

/// \ingroup mdintg
/// Tries the hops of the visit at the end of step \c istep.
///
/// Monte Carlo hops of a water between a site, such as a binding pocket, and a
/// reservoir of water around it, or within the site, at a held lambda. A hop
/// takes one water whose oxygen lies in the region of the site and the
/// reservoir to a point of a void voxel, in a random orientation.
/// The void voxels open to a water, and the weights by which a hop draws among
/// them, are decided by its environment alone, so they are the same before and
/// after the hop.
///
/// Each hop is out of the site, within it, or into it, with fixed chances.
/// With k tries, k candidates are drawn and one is chosen by its Boltzmann
/// weight, and the hop is accepted on the ratio of the Rosenbluth weights of
/// the new and the old site (Frenkel and Smit, Understanding Molecular
/// Simulation, Section 13.5), each the sum over the chosen or old site and k-1
/// others, times the ratio of the reverse and forward proposals. The positions and
/// the orientations of the candidates are drawn by a cheap energy, which also
/// screens the hop, and the full energy decides the ones left.
///
/// With POLAR-PREDICT the energies of a hop start from the induced dipoles of the
/// step, so that they depend on them as far as POLAR-EPS lets a solve stop
/// early: 0.0005 kcal/mol at the default.
///
/// Each hop is a line of the .wmc file. The last number is the log of its
/// acceptance ratio, and -inf if the hop ended before the ratio was found. With k
/// above 1, a hop already rejected without the energies of the others of the hop
/// back has a number above the ratio, except under WATER-MC-PROBE, which finds
/// them all.
///
/// Keywords:
///   - WATER-MC-TRIAL n [m]: visits the waters every n steps, and tries m hops at
///     each visit; off unless set, and m is 1. The hops of a visit share the
///     voids and the energy of the step until one is accepted, so 50 5 costs
///     less than 10 1 for as many hops. The steps are the same under every
///     lambda method, in each window of TI and FEP and in each phase of the
///     sample interval of OST, ABF and metadynamics, the one in which lambda
///     moves included; lambda and its velocity are held through the hop, and
///     its bias is part of the energy.
///   - WATER-MC-TYPE t...: the atom types of the waters that hop.
///   - WATER-MC-SITE r i...: a sphere of radius r around the center of atoms
///     i, of which the site is the union; the keyword may repeat, and a
///     negative number starts a range, as in -1 196 for atoms 1 to 196. The
///     radius is less than that of the reservoir, and no atom i is of a water
///     that hops, which would move the site.
///   - WATER-MC-RESERVOIR R: the reservoir holds the points within R of the
///     center of a sphere of the site and out of the site; 10.0 Angstroms.
///   - WATER-MC-MOVES out within in: the relative chances of the hops out of
///     the site, within it, and into it; 1 1 1. A hop out is undone only by a
///     hop in, so either both or neither are zero.
///   - WATER-MC-HBOND g [r]: a void voxel with a nitrogen or an oxygen within
///     r, of neither the ligand nor the hopping water, is drawn g times as often
///     as another; 1, and r is 3.3 Angstroms. The hop back then draws a water
///     that sits apart from such atoms, as a trapped one often does, g times
///     less often, so a weight above 1 helps hops within the site and hinders
///     those out of it.
///   - WATER-MC-CLEAR re [rl]: a void voxel has no heavy atom of the
///     environment within re and none of the ligand within rl times the van
///     der Waals lambda, or one minus it for ligand 2 of a dual topology; 2.5
///     Angstroms, and rl equals re unless given. A water can sit in a partly
///     decoupled ligand, and must be free to hop from there. The 1 Angstrom an
///     atom of a candidate keeps from any other atom scales with the ligand
///     the same way.
///   - WATER-MC-GRID h: voxel spacing; 0.4 Angstroms.
///   - WATER-MC-TRIES k [g]: candidates of each hop, each the full energy
///     finds; 1 64. With g above 1, each candidate is one of g positions, drawn as one
///     would be, kept by its weight in the cheap energy (the mean of
///     exp(-u/kT) over its orientations, see WATER-MC-ORIENT) and none that
///     overlaps an atom; so are the others of the hop back, and the old site is
///     one of g with g - 1 drawn from the part the water leaves. The weight of
///     each candidate in the ratio of the Rosenbluth weights is then
///     exp(-(U - u)/kT) times the mean of exp(-u/kT) over its g positions and
///     their m orientations, u that of the one kept. A hop finds up to
///     2k full energies and 2kgm cheap ones in one batch. 1 1 with WATER-MC-ORIENT 1
///     draws uniform points and orientations, without the cheap energy. kg is
///     at most 10000.
///   - WATER-MC-ORIENT m: each candidate, and the old site, takes m
///     orientations of the water at its point, the old site its own and m-1
///     drawn, and a candidate keeps one drawn by exp(-u/kT), u being the cheap
///     energy. An orientation that overlaps another atom has no weight. The
///     weight of each site in the ratio of the Rosenbluth weights then becomes
///     exp(-(U - u)/kT) W/m, where W sums exp(-u/kT) over its m orientations
///     (Frenkel and Smit, Section 13.2). Any u keeps the sampling exact; a good
///     one raises the acceptance. 16; 1 draws uniform orientations.
///   - WATER-MC-CHEAP rc [s]: the cheap energy of WATER-MC-ORIENT and
///     WATER-MC-TRIES k g, s times that of the water with the atoms near its
///     oxygen, by the pair functions of the full energy without cutoffs or
///     tapers: the multipoles at the electrostatic lambda
///     (charge penetration damped for HIPPO and AMOEBA+), or the partial
///     charges; the buffered 14-7 or Lennard-Jones van der Waals between the
///     sites reduced toward their neighbors; HIPPO Pauli repulsion and damped
///     dispersion; and HIPPO or AMOEBA+ charge transfer, its group weight
///     taken. A pair with the ligand takes the soft core of the full energy at
///     its coupling, and each van der Waals or repulsion pair is capped at 100
///     kcal/mol. A molecule of up to 500 atoms with an atom within rc of the
///     oxygen counts whole, a larger one by its atoms within rc. rc is 7.0
///     Angstroms, at least 3, and at most 1.5 less than half the box; s is 0.8 with
///     WATER-MC-DPOLAR and 1 without it.
///   - WATER-MC-DPOLAR g: adds g times the energy of direct dipoles to the cheap
///     energy of AMOEBA: the change of -1/2 sum al F^2 that the water makes, over
///     its atoms and the neighbors, F being the field of the permanent multipoles
///     with the Thole damping and the groups of the direct field, damped by
///     erfc(0.4 r) besides and cut at 7 Angstroms. That stands for the mutual
///     polarization, which would need a solve for each orientation. g is 2.2, fit
///     with the s of WATER-MC-CHEAP to the full energies of the hops in a host and
///     guest in water; OFF leaves it out, as HIPPO and AMOEBA+ do.
///   - WATER-MC-SCREEN b: when the hops use the cheap energy, a hop is first
///     tested on it alone, and the full energies are found only if it passes.
///     With S the acceptance ratio by the cheap energy, and ln S moved toward 0
///     by b, the hop passes with the chance min(1, S) and is then accepted with
///     min(1, R/S), R being the ratio by the full energy. The S of the hop back
///     is 1/S, so any b keeps the sampling exact (Christen and Fox, J. Comput.
///     Graph. Stat. 14, 795, 2005). A small b saves more full energies and
///     loses more good hops to the error of the cheap energy. b is 6.0, in kT;
///     OFF finds the full energies of every hop.
///   - WATER-MC-PROBE: finds and logs the acceptance ratio of every hop and
///     rejects it, unscreened, leaving the dynamics alone. The mean acceptance min(1, ratio)
///     of the hops out tried in one state, times the chance of a hop out, over
///     that of the hops in tried in the other, times the chance of a hop in, is
///     the ratio of the probabilities of the two states.
void waterMonte(int istep);

/// \ingroup mdintg
/// Prints the hop statistics and closes the log.
void waterMcFinal();
}
