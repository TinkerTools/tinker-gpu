#pragma once
#include "ff/energybuffer.h"
#include "ff/potent.h"
#include "ff/precision.h"
#include "tool/rcman.h"
#include <string>
#include <vector>

namespace tinker {
/// \ingroup ff
/// \page colvar  Collective variables
///
/// A collective variable (CV) is a scalar function q(x) of the atomic
/// positions. The keywords define named atom sets and named CVs on them:
///
/// ```
/// cv-atoms  na  1
/// cv-atoms  cl  2
/// cv        r   distance  na  cl
/// ```
///
/// Each CV-ATOMS line adds atoms to the named set; "-i j" is the range i to j,
/// and lines with the same name append. Key lines take no trailing comments.
///
/// Only the CVs a RESTRAIN-CV line restrains are set up and evaluated,
/// with the atom sets they use; any other CV line is read and checked, then
/// left out, and nothing is set up with the restraint off (Potent::COLVAR).
/// The geometric restraints of the RESTRAIN-POSITION, RESTRAIN-PLANE,
/// RESTRAIN-DISTANCE, RESTRAIN-ANGLE, RESTRAIN-TORSION and RESTRAIN-GROUPS
/// keywords are CVs too (see below); the energy of both is the Geometric
/// Restraints term.
///
/// Every CV type returns the same three things on the device, so that the
/// restraint never needs to know the type:
///    - its value q;
///    - its gradient as a sparse list of slots, each an atom and dq/dx of that
///      atom; the slots of a CV are fixed when the data are set up;
///    - the tensor W, `W[3*a+b]` = sum over the slots of x_a dq/dx_b, with the
///      positions unwrapped the same way q sees them; a term `V(q)` adds
///      `dV/dq W` to the virial.
///
/// The atoms of a set need not be contiguous, nor in one molecule, and are
/// weighted by their masses. Names start with a letter and are not case
/// sensitive.
///
/// ### Sets that span molecules
///
/// In a periodic box each molecule has a copy in every cell, so a set that
/// spans molecules needs one copy of each. A molecule is kept whole, as
/// Tinker stores it: its atoms are offsets from one another, never imaged.
/// Each other molecule of the set is placed whole, moved by the lattice
/// vector that puts its center (the mass-weighted center of the whole
/// molecule, every atom of it, whatever atoms the set takes) at the copy
/// nearest the center of the anchor molecule, the molecule of the first atom
/// of the set. Two strands of a duplex, whose centers nearly coincide, are
/// thus placed right in any orientation, even when the set takes the two
/// ends of the duplex. (Imaging each atom from the first atom instead reads a
/// set larger than half the box wrong in most orientations, and jumps as an
/// atom crosses half the box.) The move is a lattice vector, so the gradient
/// and W are those of the placed atoms. Every molecule of a set must be whole
/// at the start, as in the references (a bond longer than the inscribed radius
/// of the box is refused): offsets within a molecule are never imaged, and a
/// run moves molecules whole. Only a set of one atom that no CV but POSITION
/// uses, such as that of a RESTRAIN-POSITION line, may be in a split molecule,
/// since nothing else of the molecule is read.
///
/// The copy nearest a center is certain only while it is well within half the
/// box: a center that reaches the inscribed radius of the box
/// (#boxInscribedRadius) switches to the opposite copy, and the CV jumps. So a
/// center placed more than the inscribed radius less 1 A from where it is
/// placed against is refused at the start and in each reference; during
/// dynamics the device raises a flag, and the run stops at the next trajectory
/// save (#colvarCheckWrap). A rejected Monte Carlo trial (a volume move, a
/// water hop) puts the flag back as it was (#colvarWrapKeep,
/// #colvarWrapRestore), so only states the system takes count. A bound complex
/// (duplex strands, a ligand in its pocket, the chains of a protein) stays far
/// inside the limit; it is reached only when the molecules come apart, or by a
/// set spread over the box, such as loose waters. Without a periodic box
/// nothing is placed.
///
/// ### The data, by example
///
/// ```
/// cv-atoms  lig   10 11 12
/// cv-atoms  pock  3 7
/// cv-atoms  na    20
/// cv  d1  distance  lig  pock
/// cv  d2  distance  na   lig
/// restrain-cv  d1  10.0  2.5  to  8.0
/// restrain-cv  d2   5.0  3.0  to  6.0
/// ```
///
/// lig holds three ligand atoms, pock two pocket atoms that are not
/// contiguous, and na an ion; lig is used by both CVs.
///
/// The arrays store atoms 0-based, so input atom 10 is stored as 9; below, x9
/// and m9 are the position and mass of stored atom 9. The sets are numbered in
/// the order they first appear (lig 0, pock 1, na 2), the CVs in their order
/// (d1 0, d2 1).
///
/// Counts:
/// ```
/// nset   3                      number of atom sets
/// nsat   3 + 2 + 1 = 6          atoms in all the sets, the length of satom
/// ncv    2                      number of CVs
/// nslot  (3+2) + (1+3) = 9      gradient slots in all the CVs
/// ```
///
/// Atom sets, per set or per entry of satom:
/// ```
/// satom   [9,10,11, 2,6, 19]          the atoms of every set, one after another
/// srange  [[0,3],[3,5],[5,6]]         [first, one past last) entry of each set
/// sown    [0,0,0, 1,1, 2]             set of each entry, the inverse of srange
/// sminv   [1/M_lig,1/M_pock,1/M_na]   one over the mass of each set
/// ```
/// A set is stored once, however many CVs use it.
///
/// CVs, per CV:
/// ```
/// type  [DISTANCE,DISTANCE]   ColvarType
/// iarg  [[0,1,-,-],[2,0,-,-]] integer arguments by type; DISTANCE: sets A and B
/// slot  [[0,5],[5,9]]         [first, one past last) gradient slot of each CV
/// ```
///
/// Gradient slots, each owned by one CV; a DISTANCE has the atoms of set A,
/// then those of set B, so the atoms of lig appear in the slots of both CVs:
/// ```
/// gatom  [9,10,11,2,6, 19,9,10,11]   atom of each slot
/// gcv    [0,0,0,0,0, 1,1,1,1]        CV of each slot, the inverse of slot
/// grad   output: dq/dx of the atom of each slot
/// ```
/// A consumer adds `dV/dq grad[g]` to the gradient of atom `gatom[g]` for every
/// slot, whatever the type of the CV.
///
/// Results and scratch:
/// ```
/// val   output: q of each CV
/// w     output: W of each CV; for a DISTANCE, r (x) u
/// ssum  scratch: center of each set minus its first atom, summed by atomics
/// ```
///
/// ### The evaluation
///
/// The RESTRAIN-CV term (ecolvar) evaluates all the CVs at once in every energy
/// call, in two passes after ssum is zeroed:
///    - one thread per entry j of satom: s = sown[j], and the mass-weighted
///      offset of atom satom[j] from the first atom of s, placed as above,
///      is added to ssum[s] (fixed-point atomics in mixed
///      precision, so the sum does not depend on the order; one set of
///      atomics per warp when all its lanes are in one set). In the example,
///      j = 1 is stored atom 10 (input atom 11), the second atom of lig; it
///      adds (m10/M_lig)(x10 - x9) to ssum[0].
///    - one thread per slot g: i = gcv[g], the centers of the sets of CV i
///      from ssum, then q and the unit vector u; `local = g - slot[i][0]`
///      picks an atom of set A (weight +m sminv[A]) or of set B (weight
///      -m sminv[B]), and grad[g] = weight u. The first slot of a CV also
///      writes val and w. In the example, g = 7 is in d2 with A = na and
///      B = lig; local = 2 passes the one atom of na, so it is entry 1 of lig,
///      stored atom 10, and grad[7] = -(m10/M_lig) u.
///
/// A type that combines CVs would be evaluated after the CVs it names. With
/// RMSD CVs, two more passes run between these two; see below. With
/// a set spanning molecules, one thread per atom of those molecules first sums
/// the centers of the molecules (mcsum, one row per molecule, #Colvar::mcatom);
/// sctr and sanc then name the rows an entry is placed by. The sums place a
/// set only where they are read: a set of a DISTANCE, ANGLE, TORSION or
/// POSITION, or of a fit record. Set A of an RMSD CV fitted on another set is placed slot by
/// slot instead (#Colvar::gplace), so its own molecules are never placed
/// against one another, only against the fit set.
///
/// ### RMSD
///
/// ```
/// cv-reference  holo  holo.xyz
/// cv-reference  apo   apo.xyz
/// cv  dbc   rmsd  lig   holo  fit site
/// cv  hapo  rmsd  host  apo
/// cv  dgas  rmsd  lig   holo  fit none
/// cv  dm    rmsd  lig   holo  fit site  mass
/// ```
///
/// CV-REFERENCE names a Tinker xyz file with the atom numbering of the system,
/// read when the CVs are set up; each set takes the coordinates of its atoms
/// from it by number, so the file must hold every atom a set uses, and the
/// sets of one CV are in one frame by construction. The reference atoms are
/// placed as the CVs place the atoms, molecule by molecule from the anchor
/// (the first atom of the fit set), in the box of the box line after the
/// title, or in the box of the system without one. Each molecule must be
/// whole in the file (a bond longer than the inscribed radius is refused), and
/// a molecule whose center places others (one of a set spanning molecules, or
/// of A outside F) must be there with every atom; a set within one molecule
/// needs only its own atoms. A frame saved with its molecules wrapped into the
/// box thus serves as it is.
///
/// `cv name rmsd A ref [fit F | fit none] [mass]` is the RMSD of set A from
/// the reference after a least-squares fit of set F onto it, with no refit
/// on A: dbc above is the ligand in the frame of the binding site (the DBC of
/// Salari et al., JCTC 2018). With no FIT, or FIT A, the set is fitted on
/// itself (hapo, a host restrained to its apo structure). FIT NONE uses the
/// fixed lab frame, for a gas-phase leg, and is refused in a periodic box.
/// The weights are uniform, or mass weights with MASS; they sum to one over
/// each set. A fit set needs at least three atoms and is refused if at the
/// reference it is too close to a line to fix a rotation.
///
/// With w the weights, x the positions as offsets from the first atom of F
/// (placed as above) and y the reference minus its weighted centroid over F:
///    - C = sum_F w x y^T and xc = sum_F w x (no centroid subtraction is
///      needed, since sum_F w y = 0);
///    - the rotation R from the top eigenvector q of the 4x4 matrix N(C) of
///      Horn (1987), found by Jacobi sweeps in `real`;
///    - res = R (x - xc) - y over A, and d = sqrt(sum_A w |res|^2), from the
///      residuals, not from the top eigenvalue, which would cancel at small d.
///
/// With FIT NONE, R = I, xc = 0 and x is absolute. The gradient over A is
/// w R^T res / d. Over F (a fit set other than A) it is w (B y - t), with
/// t = R^T sum_A w res / d and B = dd/dC by the adjoint of the eigenproblem:
/// g_q = dd/dq through R(q), v = sum_k>0 e_k (e_k . g_q) / (l_0 - l_k) over
/// the other eigenpairs, and B from v q^T through N(C). A self-fit has
/// B = t = 0, so only the slots of A. W comes in closed form at the first
/// slot from the sums below. At d = 0 the gradient is zero, and an eigenvalue
/// within 1e-6 (1e-12 in double) of the largest, relative to it, adds no term
/// to v: two rotations that fit equally well have no unique derivative.
///
/// Fit records: one per distinct fit set, reference and weighting, grouped by
/// set. The example has three: site/holo uniform (dbc) and site/holo mass (dm),
/// both over the entries of site, and host/apo uniform (hapo); dgas has none.
/// ```
/// nfit   number of fit records
/// sfit   [first, one past last) record of each set
/// foff   first entry of each record in fwt and fyref, aligned with satom
/// fwt    weight of each fit entry
/// fyref  y of each fit entry
/// fsum   scratch: sum of w x (3) and C (9) per record, fixed-point atomics
///        (ssum, fsum and csum share one allocation, zeroed at once)
/// frot, fcen, feval, fevec   output: R, xc and the eigenpairs per record
/// ```
/// Per RMSD CV: iarg = [A, fit record (-1 with FIT NONE), anchor set (-1
/// with FIT NONE), 1 for a self-fit]; slots of A, then those of F when it is
/// not A (an atom in both has two slots); csum, scratch: sum_A w |res|^2 (1),
/// w res (3) and w res (x) (x - xc) (9), indexed by CV (one row for every
/// CV, unused by the other types). Per slot: sref, y of the atom of the
/// slot (the absolute reference with FIT NONE), and gwt, its weight; zero for
/// DISTANCE slots.
///
/// The atoms of A are placed as those of F: an atom in a molecule of F as F
/// places that molecule, and a molecule of A with no atom in F (a ligand) at
/// the copy whose center is nearest the fit center xc of F (the pocket),
/// under the same limit; its center then needs a row, summed with the sets.
/// gplace holds, per slot of A, the row of its molecule and the row it is
/// placed against (-2 for xc).
///
/// The passes: the satom kernel also adds w x and w x y^T of each entry to
/// fsum of every record of its set, from the offset it finds for ssum; one
/// thread per record then solves the fit; on CUDA, one warp per CV-PERMUTE
/// group picks its labelling (see below); one thread per slot of A adds the
/// residual sums to csum; and the slot kernel takes d, the gradient and W
/// from them. Without an RMSD CV only the two passes above run. Every sum
/// is added once per warp when the lanes that add anything add to one record
/// or CV, as for ssum.
///
/// On CUDA each pass is a kernel, but a pass over few atoms takes less time
/// than the start of its kernel. With few entries in every pass
/// (#Colvar::oneblock), as in most keys, a single kernel of one thread block
/// instead zeroes the sums and runs all the passes, each after a barrier. The
/// passes are the same code either way, and the results agree to round-off.
///
/// ### Symmetric atoms
///
/// ```
/// cv-atoms    lig  -197 205
/// cv-permute  lig  204 205  /  205 204
/// cv-permute  lig  198 199 200 201  /  199 198 201 200
/// cv  dbc  rmsd  lig  holo  fit site
/// ```
///
/// Atoms that the force field cannot tell apart, the two oxygens of a
/// carboxylate or the mirror pairs of a ring, have no fixed labels: the
/// molecule turned to swap them is the same state, but a labelled RMSD reads
/// it far from the reference. CV-PERMUTE gives a group of such atoms of a set
/// and the other labellings it may take, and every RMSD CV of the set then
/// takes, for each group, the labelling that fits best. The first list is the
/// atoms of the group, and each list after a slash is one more labelling:
/// atom a_k of the first list takes the reference position of atom b_k of
/// that list, so `1 2 3 / 2 3 1` gives atom 1 the reference of atom 2. The
/// identity is always the first labelling. One line is one group, and the
/// groups of a set share no atom; ranges "-i j" read as in CV-ATOMS, and a
/// group may swap whole molecules: `-1 6 / -4 6 -1 3` swaps the waters of
/// atoms 1 to 3 and 4 to 6.
///
/// With R fixed by a fit set that holds no atom of a group (FIT on another
/// set, or FIT NONE), the RMSD is a sum over the atoms, and each group adds
/// the least sum of w |res|^2 over its labellings, the first of them on a tie
/// (one exact to round-off may go either way: CUDA and OpenACC add the costs
/// in different orders). The CV is continuous; its gradient is that of the
/// labelling taken, exact away from a tie, where it jumps (for a flat-bottom
/// restraint, only outside the walls, where the restraint acts). A labelling
/// that moved the fit would make the choice and the rotation depend on each
/// other, so a set with groups may not be fitted on itself, a fit set may
/// hold no atom of a group of A, and a set with groups may not be a fit set.
/// Each a_k and b_k must have the same atom type and mass (so the weights,
/// uniform or MASS, agree). Every other type of CV ignores the groups: equal
/// masses leave the center of a set the same under any labelling. A group of
/// n atoms and L labellings costs, per evaluation, n placed atoms and L n
/// cheap terms shared by one warp on CUDA, and n ceil(L/4) placed atoms in
/// each of its n slots with OpenACC: nothing for a few atoms.
///
/// A restraint on the symmetric CV is a different restraint from one on the
/// labelled CV, and its free energy in each leg differs (by up to kT ln of
/// the number of labellings), but every leg of one cycle must use the same
/// CV, and then the cycle closes either way; the symmetric CV no longer holds
/// physically identical states outside its walls.
///
/// On the device, one record per group of A of each RMSD CV (#Colvar::prow)
/// lists in #Colvar::pmap, for each labelling, the slot whose reference each
/// atom takes, and #Colvar::gperm gives each slot its record and place. On
/// CUDA a pick pass before the residual pass gives each record one warp: each
/// lane places its atoms of the group once (into #Colvar::prp), the warp sums
/// the cost of each labelling, and the lanes write the slot of the reference
/// each atom takes in #Colvar::gref. With OpenACC the residual pass instead
/// finds the labelling in every slot of the group alike (#colvarPermChoose)
/// and writes gref itself. gref holds each slot's own from setup, so only
/// the slots of the groups are ever written; the residual and slot passes
/// both read it, so the sums, the gradient and W all follow one labelling.
///
/// ### The RESTRAIN-CV restraint
///
/// One RESTRAIN-CV line restrains one CV, in the Tinker convention of the
/// RESTRAIN keywords, with no factor of one half: E = K d^2, d the distance of
/// q past a wall or from a center; a term that CVTERM switches like the others
/// (Potent::COLVAR). The plain forms are fixed, and words after them make the
/// restraint follow lambda:
///
/// | words after the CV       | restraint                                  |
/// |--------------------------|--------------------------------------------|
/// | K q0                     | fixed harmonic about q0                    |
/// | K qlo qhi                | fixed flat bottom, walls qlo and qhi       |
/// | K qlo qhi ON             | flat bottom switched on, strength g        |
/// | K qlo qhi OFF            | flat bottom switched off, strength 1 - g   |
/// | K qlo qhi TO qlo1 qhi1   | flat bottom whose walls move with g        |
/// | K q0 TO q1               | harmonic whose center moves with g         |
///
/// ON, OFF and TO are not case sensitive. Six words are either of the last
/// two forms, told apart by the words. A key that names CV-LMDA-MAP with no
/// restraint that follows lambda gets a warning, at every setup of such a
/// key: the map then drives nothing. g is the collective variable sub-lambda:
/// it follows the main lambda by CV-LMDA-MAP, or by the identity when no map
/// is named at all, and is held at CV-LAMBDA when other maps are named but not
/// this one; all the restraints that follow lambda follow the same g.
///
/// ### Fixed restraints
///
/// ```
/// restrain-cv  d1   10.0  2.5
/// restrain-cv  dbc   5.0  0.0  0.8
/// ```
/// (the CV, K, and q0, or qlo and qhi) holds a CV with E = K f(q), where
/// f = (q - qhi)^2 above qhi, (qlo - q)^2 below qlo and 0 between them; one
/// value is a harmonic about it (qlo = qhi = q0), as RESTRAIN-DISTANCE reads
/// one distance. A fixed restraint needs no LAMBDA keyword and adds nothing to
/// the lambda derivatives; with LAMBDA-DERIV it still runs in their channel
/// and adds zeros there. A key with only fixed restraints may take a relative
/// leg (REL-STAGE). Its walls follow the rules of the switched form below,
/// those of a torsion too.
///
/// ### Moving-center restraints
///
/// ```
/// restrain-cv  d1  10.0  2.5  to  8.0
/// ```
/// (the CV, K, the center qmin at g = 0, TO, and the center qmax at g = 1)
/// moves the center of a harmonic restraint with lambda: E = K (q - q0)^2 with
/// q0 = qmin + g (qmax - qmin). It needs LAMBDA, as do the switched and moving
/// flat bottoms below, and applies at the lambda of the moment with or without
/// LAMBDA-DERIV. Its gradient is 2K (q - q0) dq/dx and its virial
/// 2K (q - q0) W. With
/// dq = qmax - qmin and dq0 = g' dq, its lambda derivatives are
/// dE/dL = -2K (q - q0) dq0 and d2E/dL2 = 2K dq0^2 - 2K (q - q0) g'' dq, the
/// derivative of dE/dL over the atoms is -2K dq0 dq/dx, and that of the virial
/// -2K dq0 W; the lambda derivatives go to their own channel,
/// LmdaTerm::COLVAR. The slot kernel adds the restraint as it writes each
/// slot: the gradient of the atom of every slot, and the energy, virial and
/// lambda derivatives from the first slot of the CV.
///
/// Every lambda method sees the restraint through the energy at its lambda:
/// OST, metadynamics and ABF, Monte Carlo lambda moves, TI, FEP and BAR. What
/// they find is the free energy of moving the restraint center, G(L) =
/// -kT ln int exp(-E/kT) dx, with the volume element of q in it; for a
/// distance, the r^2 of 4 pi r^2 dr puts <q> above q0. It becomes the PMF
/// -kT ln P(q) only once the restraint is taken out by reweighting. A stiff K
/// makes E(L) steep, so keep a lambda step, LAMBDA-MC-MOVE or that of the
/// lambda particle, small enough that K (dq dL)^2 stays near kT. The OST
/// estimate reweights the cells of its bias and needs an HBIAS large enough to
/// flatten them.
///
/// ### Switched flat-bottom restraints
///
/// ```
/// restrain-cv  dbc   10.0  0.0  0.5  on
/// restrain-cv  hapo   5.0  0.0  0.8  off
/// ```
/// (the CV, K, qlo, qhi, and ON or OFF) keeps the walls in place
/// and switches the strength instead: E = s K f(q), with f = (q - qhi)^2 above
/// qhi, (qlo - q)^2 below qlo and 0 between them (qlo = 0 leaves an upper wall
/// only for a distance or an RMSD; qlo = qhi is a harmonic about one point),
/// and s = g, the collective variable sub-lambda, so the restraint is off at
/// g = 0 and full at g = 1, or s = 1 - g with OFF. With s' = +-g' and
/// s'' = +-g'' (minus with OFF), dE/dq = s K f', dE/dL = s' K f,
/// d2E/dL2 = s'' K f and the derivative of dE/dL over q is s' K f'; the
/// gradient, the virial and their lambda derivatives follow as for the moving
/// center. E is linear in s, so dE/dL stays finite at both ends; f has a
/// continuous first derivative at the walls and a jump in its second. All the
/// forms, fixed or not, can be mixed in one key, all of those that follow
/// lambda following the one CV sub-lambda.
///
/// ### Moving flat-bottom restraints
///
/// ```
/// restrain-cv  dbc   10.0   0.0    2.0  to    0.0    8.0
/// restrain-cv  eth1  50.0  30.0  150.0  to  210.0  330.0
/// ```
/// (the CV, K, qlo and qhi at g = 0, TO, and qlo and qhi at g = 1) keeps
/// the strength full and moves the walls instead, each in a straight line:
/// qlo(g) = qlo0 + g dlo and qhi(g) = qhi0 + g dhi, with dlo = qlo1 - qlo0 and
/// dhi = qhi1 - qhi0, so a window can slide, grow or shrink (above, the upper
/// wall of a distance moves out from 2 to 8 while its lower wall stays at 0,
/// and a torsion window 120 degrees wide slides through 180 degrees).
/// E = K dev^2, where dev is the distance past the wall pressed on (q - qhi(g)
/// above, q - qlo(g) below, and 0 between them), and with dw the move of that
/// wall (dhi or dlo), dE/dq = 2K dev, dE/dL = -2K dev dw g',
/// d2E/dL2 = 2K (dw g')^2 - 2K dev dw g'' and the derivative of dE/dL over q is
/// -2K dw g'. Inside the window, or against a wall that stays in place, every
/// lambda derivative is 0. Exactly on a wall, where the derivative of dE/dL
/// over q jumps from 0 to -2K dw g', the inside value 0 is used, as at the
/// walls of the switched form; a window of zero width at both ends is the
/// moving center of qmin = qlo0 to qmax = qlo1 and keeps its move there too.
/// With the same window at both ends it is the same restraint as the fixed flat
/// bottom whatever the map does, but it still counts as following lambda, so it
/// needs LAMBDA and is refused in a relative leg. qlo must not be above qhi at
/// either end (so at none between them), the walls of an ANGLE stay within 0
/// and 180 degrees, and a TORSION window must be less than 360 degrees wide at
/// both ends. The walls of a TORSION keep the path as written, moved by whole
/// turns together so that qlo0 is within 180 degrees of 0 (as the center of a
/// moving TORSION is), so a window follows the path given (30 150 to 210 330
/// goes through 180 degrees, 30 150 to -150 -30 through 0), and its dev is the
/// deviation from the middle of the window, wrapped into [-180, 180), past half
/// its width: the nearer wall around the circle, as for the switched form. OFF
/// and TO cannot be combined; switching strength is the job of the switched
/// form. A leg that moves a window from the walls of one flat bottom to those
/// of another meets both at its ends, so the legs that hold them join it with
/// no correction.
///
/// Mutated atoms share the main lambda through the sub-lambda maps, so a
/// double-decoupling run keeps the restraints of the complex on while the
/// ligand is switched off: the restraint leg switches them on (CV-LMDA-MAP,
/// with ELE-LAMBDA, POL-LAMBDA and VDW-LAMBDA held at 1), and the
/// electrostatic and van der Waals legs hold them on (CV-LAMBDA 1 and no
/// CV-LMDA-MAP, with ELE-LMDA-MAP or VDW-LMDA-MAP driving the ligand). The
/// release leg holds the ligand decoupled (ELE-LAMBDA, POL-LAMBDA and
/// VDW-LAMBDA 0) and switches the restraints off, with OFF on the same lines
/// and CV-LMDA-MAP; the analytic correction for releasing a decoupled ligand
/// is outside the run. An OFF line and an ON line on two CVs hand a set over
/// from one restraint to another, such as a host from its apo to its holo
/// structure. A relative leg (REL-STAGE) is refused with any restraint that
/// follows lambda.
///
/// ### Angle and torsion
///
/// ```
/// cv-atoms  r0  113
/// cv-atoms  c0  115
/// cv-atoms  m0  181
/// cv-atoms  e0  184
/// cv  eth0  torsion  r0  c0  m0  e0
/// cv  bend  angle    lig  site  core
/// restrain-cv  eth0  10.0  -150.0  -30.0
/// restrain-cv  bend   5.0    90.0
/// ```
///
/// `cv name angle A B C` is the angle at the center of B between the centers
/// of A and C, from 0 to 180 degrees; `cv name torsion A B C D` is the torsion
/// of the four centers about B-C, from -180 to 180 degrees, with the sign of
/// RESTRAIN-TORSION. Sets of one atom give the ordinary bond angle and
/// torsion; each bond vector between two centers is imaged as a DISTANCE is.
/// Neighboring sets must differ, A and C must differ, and B and D, and A and
/// D, of a torsion.
///
/// The units are those of RESTRAIN-ANGLE and RESTRAIN-TORSION: RESTRAIN-CV
/// takes the walls and centers in degrees and K in kcal/mol/rad^2, with
/// E = K d^2 for d in radians and no 1/2; the CV itself is kept in radians. A
/// torsion is periodic as in RESTRAIN-TORSION: the walls of its fixed and
/// switched forms are put in (-180, 180], qlo above qhi is the arc through 180
/// degrees (`10.0 150.0 -150.0` holds a torsion near 180), and outside the
/// walls the nearer wall around the circle applies. Walls a whole turn or more
/// apart, in either order, are refused, since no wall means no line; so
/// `180 -180`, which RESTRAIN-TORSION takes as a torsion held at 180, is
/// written here as the one wall `180`. A moving center goes from qmin to qmax
/// as written, so `-90 90` and `-90 -270` are different paths, and the
/// deviation from it is wrapped into [-180, 180). Unlike RESTRAIN-TORSION, a wall of 0 is a wall,
/// and the walls are never taken from the structure. An angle is not
/// periodic, keeps qlo not above qhi, and takes walls and centers from 0 to
/// 180 degrees.
///
/// Collinear centers have no defined plane, and the CVs keep the floors of
/// Tinker (egeom1.f). An angle of exactly 0 or 180 degrees has a zero
/// gradient. A torsion whose A, B and C (or B, C and D) are collinear reads 0
/// and loses the gradient of that side only; the other side still pulls. A
/// restraint should keep its angles, and the bond angles of its torsions, away
/// from 0 and 180 degrees.
///
/// One distance, two angles and three torsions between three host and three
/// guest atoms are a Boresch restraint; FREEFIX gives its release correction.
/// The FREEFIX formula is for harmonic restraints E = K d^2 / 2, so enter 2K
/// for each of the six force constants of these CVs, which have no 1/2; K as
/// written puts the correction off by kT ln 8, 1.23 kcal/mol at 298 K. The
/// formula holds only for harmonic restraints, here the fixed form `K q0`, or
/// a switched one with qlo equal to qhi at full strength. RESTRAIN-ANGLE and
/// RESTRAIN-TORSION have no 1/2 either.
///
/// ### Position and plane
///
/// ```
/// cv  tether  position  lig  1.0  2.0  3.0
/// cv  slab    plane     lig  Z  5.0
/// restrain-cv  tether  10.0  0.0  2.0
/// restrain-cv  slab     5.0  0.0  1.0
/// ```
///
/// `cv name position A x0 y0 z0` is the distance from the center of set A to
/// the fixed point (x0, y0, z0), and `cv name plane A X|Y|Z v` the distance
/// from the center to the plane x = v (or y, or z), the one coordinate only;
/// the axis letter is not case sensitive. Both are one type, POSITION, with a
/// mask of the axes it reads. As RESTRAIN-POSITION and RESTRAIN-PLANE do, it
/// takes the vector from the point to the center, zeroes the axes the mask
/// leaves out, then images it in a periodic box whatever the molecules, so
/// a tether holds the nearest copy of the set; q is the length of that vector.
/// The gradient is the exact derivative, the unit vector with the axes the
/// mask leaves out zeroed, times the weight of the atom in its set; in a box
/// whose lattice vectors are not along the axes the image can move a plane
/// vector off its axis, and then Tinker also pulls a RESTRAIN-PLANE atom
/// along the other axes, which this does not. At q = 0
/// the gradient is zero. W is the vector times the gradient of the center, as
/// for RESTRAIN-POSITION and RESTRAIN-PLANE; it is the strain derivative only
/// for a point at the origin, since a strain of the box moves the atoms but
/// not the point, and for a plane only on the diagonal: a shear y += e z
/// moves the center off the plane y = 0 by e z, which the zeroed axes of W
/// leave out.
/// A set spanning molecules is placed as for a DISTANCE. q is never negative,
/// so the lower wall of a flat bottom is 0 for a sphere or a slab about the
/// point or plane.
///
/// ### The restrain-* keywords
///
/// Tinker reads the RESTRAIN-POSITION, RESTRAIN-PLANE, RESTRAIN-DISTANCE,
/// RESTRAIN-ANGLE, RESTRAIN-TORSION and RESTRAIN-GROUPS lines (kgeom.f), with
/// their defaults: a missing range is the value at the start, measured as the
/// CVs measure it. Each restraint it keeps becomes a CV with a fixed
/// RESTRAIN-CV restraint (E = K f(q), no lambda), on sets of one atom, or of
/// the atoms of a group (GROUP; group 0 is the atoms in no group):
///
/// | keyword            | CV                                | K, qlo, qhi             |
/// |--------------------|-----------------------------------|-------------------------|
/// | RESTRAIN-POSITION  | POSITION, all axes                | force, 0, radius        |
/// | RESTRAIN-PLANE     | POSITION, one axis                | force, 0, range         |
/// | RESTRAIN-DISTANCE  | DISTANCE of two atoms             | force, low, high        |
/// | RESTRAIN-ANGLE     | ANGLE of three atoms              | force, low, high (deg)  |
/// | RESTRAIN-TORSION   | TORSION of four atoms             | force, low, high (deg)  |
/// | RESTRAIN-GROUPS    | DISTANCE of two groups            | force, low, high        |
///
/// These follow RESTRAINTERM (Potent::GEOM), and the RESTRAIN-CV lines follow
/// CVTERM; both add to the Geometric Restraints energy, and count there one
/// per line. The sets of one atom are shared by the restraints that use the
/// atom. So an angle or torsion between molecules images each bond vector,
/// as Tinker does, and a group spanning molecules is placed whole as any set
/// is, under the same limit and the same check at each trajectory save. A
/// torsion whose walls are -180 and 180, a whole turn, holds nothing, and adds
/// no energy; walls of 180 and -180 hold it at 180. Under RESPA all of these
/// are fast terms, or all slow when a RESTRAIN-CV line takes its lambda
/// derivative (#respaTSConfig). Chirality, basin and wall restraints
/// (ENFORCE-CHIRALITY, BASIN, WALL) are not evaluated and are refused, as is
/// an atom that is out of range or has no mass. The mapped CVs have names with a
/// space in them, such as "RESTRAIN-DISTANCE 2" (the second distance
/// restraint), so they never meet a CV of a key; #colvarFind does not find
/// them.
///
/// ### LAMBDA-CV, the deprecated alias
///
/// LAMBDA-CV, the keyword RESTRAIN-CV replaces, is still read with its own
/// grammar and gives the same restraints, which may be mixed with RESTRAIN-CV
/// lines on other CVs; a CV takes one line of either. It has no fixed form,
/// and needs LAMBDA for every line. A key with LAMBDA-CV lines prints the
/// RESTRAIN-CV line of each, each line once in a run.
///
/// | LAMBDA-CV words after the CV  | RESTRAIN-CV words after the CV |
/// |-------------------------------|--------------------------------|
/// | K qmin qmax                   | K qmin TO qmax                 |
/// | FLAT K qlo qhi                | K qlo qhi ON                   |
/// | FLAT K qlo qhi OFF            | K qlo qhi OFF                  |
/// | FLAT K qlo qhi TO qlo1 qhi1   | K qlo qhi TO qlo1 qhi1         |
///
/// The same numbers mean different things under the two keywords: under
/// RESTRAIN-CV, `d1 10.0 2.5 8.0` is a fixed flat bottom with walls at 2.5
/// and 8.0, while under LAMBDA-CV it moves a center from 2.5 to 8.0. Change
/// the words with the keyword.

/// \ingroup ff
/// Types of collective variable.
enum class ColvarType
{
   DISTANCE, ///< Distance between the mass-weighted centers of two atom sets.
   RMSD,     ///< RMSD of a set from a reference structure, in the frame fitted on a set.
   ANGLE,    ///< Angle at the center of set B between the centers of A and C, in radians.
   TORSION,  ///< Torsion of the centers of sets A, B, C and D about B-C, in radians.
   POSITION, ///< Distance from the center of a set to a fixed point, over the axes of a mask (PLANE: one axis).
};

/// \ingroup ff
/// Forms of a RESTRAIN-CV restraint, as kept in column 3 of #Colvar::couple.
enum class ColvarCouple
{
   OFF = -1,   ///< Switched flat bottom turned off with lambda (qlo qhi OFF).
   CENTER = 0, ///< Harmonic restraint with a moving center (q0 TO q1).
   ON = 1,     ///< Switched flat bottom turned on with lambda (qlo qhi ON).
   WINDOW = 2, ///< Flat bottom at full strength with moving walls (qlo qhi TO qlo1 qhi1).
   FIXED = 3,  ///< Flat bottom at full strength with fixed walls, harmonic where they meet (q0, or qlo qhi).
};

/// \ingroup ff
/// Device data of the collective variables; see \ref colvar for an example.
struct Colvar
{
   // counts
   int nset;  ///< Number of atom sets.
   int nsat;  ///< Total number of atoms in all the atom sets, the length of #satom.
   int ncv;   ///< Number of collective variables.
   int nslot; ///< Total number of gradient slots in all the CVs.

   // atom sets
   int* satom;       ///< Atoms of the sets, 0-based, one set after another; a set need not be contiguous.
   int (*srange)[2]; ///< First and one past the last entry of each set in #satom.
   int* sown;        ///< Set of each entry of #satom, the inverse of #srange.
   real* sminv;      ///< One over the mass of each set.

   // CVs
   int* type;         ///< ColvarType of each CV.
   int (*iarg)[4];    ///< Integer arguments of each CV by type; DISTANCE: its sets A and B; RMSD: set A, fit record (-1 for none), anchor set (-1 for none), and 1 for a self-fit; ANGLE: sets A, B and C; TORSION: sets A, B, C and D; POSITION: set A and the axis mask (bit 0 x, bit 1 y, bit 2 z).
   real (*cpoint)[3]; ///< Fixed point of each POSITION CV, zero on the axes its mask leaves out; null without a POSITION CV.
   int (*slot)[2];    ///< First and one past the last gradient slot of each CV.
   real (*couple)[6]; ///< RESTRAIN-CV restraint of each CV: K, qmin, qmax - qmin and 0 for a moving center; K, qlo, qhi, the form, and s0 and ds of the strength s0 + ds g for a switched or fixed flat bottom: 1 (ON), 0 and 1; -1 (OFF), 1 and -1; 3 (FIXED), 1 and 0; K, qlo, qhi, 2 and the moves of qlo and qhi from lambda 0 to 1 for a moving flat bottom (TO).

   // gradient slots
   int* gatom;      ///< Atom of each gradient slot, 0-based.
   int* gcv;        ///< CV of each gradient slot, the inverse of #slot.
   real (*grad)[3]; ///< Output: dq/dx of each gradient slot.

   // results and scratch
   real* val;            ///< Output: value of each CV.
   real (*w)[9];         ///< Output: W tensor of each CV.
   grad_prec (*ssum)[3]; ///< Scratch: center of each set minus its first atom, summed by atomics; in #scratch.
   grad_prec* scratch;   ///< The fixed-point sums #ssum, #fsum, #csum and #mcsum, one after another, zeroed at once.
   int nscratch;         ///< Length of #scratch.
   int nmore;            ///< Number of CVs other than DISTANCE and POSITION; the slot kernel compiles their types in only when nonzero.
   bool oneblock;        ///< CUDA: one kernel of one thread block runs every pass, instead of a kernel per pass; set for few entries.

   // RMSD CVs; the pointers stay null without one
   int nrmsd; ///< Number of RMSD CVs.
   int nfit;  ///< Number of fit records, one per distinct fit set, reference and weighting.
   int nfent; ///< Total number of entries of the fit records, the length of #fwt and #fyref.
   int (*sfit)[2];         ///< First and one past the last fit record of each set; the records are grouped by set.
   int* foff;              ///< First entry of each fit record in #fwt and #fyref, aligned with the entries of its set.
   real* fwt;              ///< Weight of each fit entry; the weights of a record sum to one.
   real (*fyref)[3];       ///< Reference position of each fit entry, centered on the weighted reference centroid.
   grad_prec (*fsum)[12];  ///< Scratch: per record, sum of w x (3) and the correlation C, sum of w x_a y_b (9), x the offset from the first atom of the set; in #scratch.
   real (*frot)[9];        ///< Output: rotation R of each fit record, taking the centered positions onto the reference.
   real (*fcen)[3];        ///< Output: weighted center of each fit record, as the offset from the first atom of its set.
   real (*feval)[4];       ///< Output: eigenvalues of N(C) of each record, largest first.
   real (*fevec)[16];      ///< Output: eigenvectors of N(C) of each record, vector k in elements 4k to 4k+3.
   grad_prec (*csum)[13];  ///< Scratch: per CV, for an RMSD CV, sum of w |res|^2 (1), w res (3) and w res_a (x - xc)_b (9); the rows of other CVs are unused; in #scratch.
   real (*sref)[3];        ///< Reference position of the atom of each slot in the fit frame, placed as the atoms are (absolute with no fit).
   real* gwt;              ///< Weight of the atom of each slot.

   // CV-PERMUTE groups of the RMSD CVs: one record per group of set A of
   // each RMSD CV; the pointers stay null without a record, and the passes
   // then take every slot's own reference
   int* gref;              ///< Per slot of set A of an RMSD CV: the slot whose #sref it takes, itself from setup, or for a slot of a group the one the best labelling gives it, written by the pick pass (CUDA) or the residual pass (OpenACC).
   int nperm;              ///< Number of permutation records.
   int (*gperm)[2];        ///< Per slot: its record and its position k in the group, or -1 and -1 (the OpenACC residual pass).
   int (*prow)[3];         ///< Per record: its first entry in #pmap, its n atoms and its L labellings (the identity first).
   int* pmap;              ///< Per record, L rows of n slots: row l, column k is the slot whose reference atom k takes under labelling l; row 0 is the slots of the group.
   real (*prp)[3];         ///< CUDA pick-pass scratch, per slot of a group: R (p - xc) of its atom, written and read by one lane.

   // whole molecules placed by their centers; the pointers stay null when the
   // sums place no set and no RMSD CV places a molecule against its fit set
   int nmc;                ///< Number of molecule rows, the molecules whose centers place others or are placed.
   int nmcat;              ///< Atoms of all the rows, the length of #mcatom.
   int nmcpre;             ///< Entries of #mcatom summed before the sets (the rows of the sets the sums place); the rest are summed with the sets, or by the one-block kernel (#oneblock) before them too.
   int* mcatom;            ///< Atoms of the rows, row after row, 0-based.
   int* mcown;             ///< Row of each entry of #mcatom.
   int* mcref;             ///< First atom of each row, from which its center is summed.
   real* mcminv;           ///< One over the mass of each row, or 0 for a molecule with no mass, whose center is then its first atom.
   grad_prec (*mcsum)[3];  ///< Scratch: center of each row minus its first atom, summed by atomics; in #scratch.
   int* sctr;              ///< Row of the molecule of each entry of #satom, -1 in the anchor molecule of its set or in a set the sums do not place.
   int* sanc;              ///< Row of the anchor molecule of each set (that of its first atom), -1 for a set the sums do not place.
   int (*gplace)[2];       ///< RMSD slots of set A: the row of the molecule of the atom (-1: in the molecule of the anchor atom, placed as it is) and the row it is placed against, or -2 for the fit center.
   int* wrapflag;          ///< Null without molecule rows. [0]: 1 + the atom whose molecule was placed farther than #colvarPlaceLimit from where it is placed against, or 0; kept across calls. [1]: [0] as #colvarWrapKeep saved it.
};

/// \ingroup ff
/// Values of one CV copied to the host.
struct ColvarValue
{
   double q;                 ///< Value; in radians for ANGLE and TORSION, whose keys take degrees.
   std::vector<int> atom;    ///< Atom of each gradient slot, 0-based.
   std::vector<double> grad; ///< dq/dx of each gradient slot, three per slot.
   double w[9];              ///< W tensor.
};

/// \ingroup ff
/// Whether the CVs are set up and evaluated: the RESTRAIN-CV restraint
/// (CVTERM) or the restrain-* restraints (RESTRAINTERM) are on.
inline bool colvarActive()
{
   return use(Potent::COLVAR) or use(Potent::GEOM);
}
/// \ingroup ff
/// Sets up the CVs (#colvarActive): with the RESTRAIN-CV restraint
/// (Potent::COLVAR), parses the CV-ATOMS, CV-PERMUTE, CV-REFERENCE, CV,
/// RESTRAIN-CV and LAMBDA-CV keywords; with the geometric restraints
/// (Potent::GEOM), maps the restrain-* restraints of Tinker onto CVs; then
/// sets up the CVs on the device. Every refusal comes before the first device
/// array. The host side is in ff/colvarhost.h.
void colvarData(RcOp);
/// \ingroup ff
/// \return Number of collective variables, those of the restrain-* keywords
/// included.
int colvarCount();
/// \ingroup ff
/// \return Number of the RESTRAIN-CV and LAMBDA-CV lines, one per CV of a key.
int colvarUserCount();
/// \ingroup ff
/// \return Index of the CV of a key with this name, not case sensitive, or -1;
/// the CVs of the restrain-* keywords are not found.
int colvarFind(std::string name);
/// \ingroup ff
/// \return Name of CV \c i, in upper case.
std::string colvarName(int i);
/// \ingroup ff
/// Copies CV \c i to the host, as the last energy call with the CVs active
/// (#colvarActive) evaluated it, after the device work queued so far.
void colvarCopyOut(int i, ColvarValue& v);
/// \ingroup ff
/// Refuses to go on once a molecule of a CV set has been placed farther than
/// the inscribed radius of the box less 1 Angstrom from where it is placed
/// against, in any energy call so far: past half the box its nearest copy
/// would switch and the CV jump. Does nothing without an active CV
/// (#colvarActive).
void colvarCheckWrap();
/// \ingroup ff
/// Saves the flag of #colvarCheckWrap before the energies of a Monte Carlo
/// trial, on the device and without waiting.
void colvarWrapKeep();
/// \ingroup ff
/// Puts back the flag that #colvarWrapKeep saved, once the trial is rejected
/// (or, for a water hop, once its candidates are done): a state the system
/// does not take may not stop the run.
void colvarWrapRestore();
/// \ingroup ff
/// The farthest a placed molecule center may be from where it is placed
/// against, in a box of inscribed radius \c rin (#boxInscribedRadius).
inline double colvarPlaceLimit(double rin)
{
   return rin - 1.0;
}
/// \ingroup ff
/// Energy term of the CV restraints, RESTRAIN-CV and restrain-*: the Geometric
/// Restraints term (#eg).
void ecolvar(int vers);
}

//====================================================================//
//                                                                    //
//                          Global Variables                          //
//                                                                    //
//====================================================================//

namespace tinker {
TINKER_EXTERN Colvar colvar;

/// \addtogroup geom
/// \{

/// \brief Buffers of the Geometric Restraints term, written by #ecolvar.
TINKER_EXTERN EnergyBuffer eg;
TINKER_EXTERN VirialBuffer vir_eg;
TINKER_EXTERN grad_prec* degx;
TINKER_EXTERN grad_prec* degy;
TINKER_EXTERN grad_prec* degz;
TINKER_EXTERN energy_prec energy_eg;
TINKER_EXTERN virial_prec virial_eg[9];

/// \}
}
