#!/usr/bin/env python
"""
Residue-wise protein-ligand contact analysis from a GROMACS trajectory.

For every protein residue, and for each requested cutoff (default 3, 4, 5, 6, 7,
8 Angstrom), this computes in a single pass over the trajectory:

  1. contact probability  -- fraction of frames in which any heavy atom of the
                             residue lies within the cutoff of any ligand heavy atom.
                             A value in [0, 1].
  2. number of appearances -- number of distinct contact *episodes* (a rising edge:
                             residue goes from not-in-contact to in-contact).
  3. contact lifetime      -- mean episode duration = (total contact frames) /
                             (number of episodes). Reported in frames and ps.
  4. weighted lifetime     -- log(appearances + 1) * lifetime. This down-weights
                             contacts that are long-lived but rare relative to
                             contacts that recur many times.

and, in the same pass:

  5. ligand RMSD           -- per-frame RMSD of the ligand heavy atoms against a
                             reference frame, in Angstrom, plus its mean.
                             Reference = the first analysed frame by default, or
                             any frame chosen with --rmsd-ref-frame N.

Hydrogens are ignored throughout (heavy atoms only).

BEFORE ANYTHING IS COMPUTED you are asked, explicitly, whether the protein is
ALIGNED in the trajectory (i.e. the frames have been fitted onto a reference, as
with 'gmx trjconv -fit rot+trans'). The answer decides how the ligand RMSD is
measured, because an unfitted trajectory lets the whole complex rotate and
translate, which would swamp the ligand's own motion:

  answer 'yes' -> the ligand RMSD is measured on the coordinates as they are;
  answer 'no'  -> this script fits each frame itself. It computes the
                  least-squares rotation that superposes --align-selection
                  (default: the protein CA atoms) onto the reference frame,
                  applies that same rotation/translation to the ligand, and
                  measures the ligand RMSD on those fitted coordinates.

Either way the reported ligand RMSD is ligand motion relative to the protein, not
tumbling of the complex. Use --protein-aligned yes|no to answer in advance in a
batch script; there is no default, an answer is required.

CONTACTS are always computed from the RAW coordinates with the per-frame periodic
box, so they are identical whether or not the fitting above is applied.

Residue numbering is taken from the topology. A GROMACS .tpr renumbers residues
from 1 across the whole system, which loses the numbering of the PDB it came from;
if the resids reported here start at 1 but your input structure does not, restore
the original numbering with --resid-from original.pdb (preferred, handles gaps and
multiple chains) or --resid-offset N.

This script produces DATA ONLY -- no plots. Two files are written:

    <outdir>/<name>.npz            all metric arrays + residue metadata
    <outdir>/<name>_structure.txt  human-readable description of that .npz

The .npz is the durable artifact: plot or compare it later without re-reading the
trajectory (see compare_contacts.py).

Requirements:
    pip install MDAnalysis numpy

Usage:
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc -l LIG
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc -l LIG UNK \
        --cutoffs 4 5 6 --stride 10 --outdir contacts_output --name run1
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc \
        --ligand-selection "segid HET and not protein"

    # trajectory not fitted: let the script align it, RMSD against frame 0
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc -l LIG \
        --protein-aligned no
    # already fitted, and reference frame 500 instead of the first frame
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc -l LIG \
        --protein-aligned yes --rmsd-ref-frame 500
    # .tpr numbering restarts at 1: take the resids from the original structure
    python residue_ligand_contacts.py -s topol.tpr -f traj.xtc -l LIG \
        --resid-from original.pdb

    python residue_ligand_contacts.py --list-resnames -s topol.tpr -f traj.xtc
        (print the residue names present, to find the ligand name)
"""

import argparse
import os
import sys
import textwrap

import numpy as np

import MDAnalysis as mda
from MDAnalysis.analysis.align import rotation_matrix
from MDAnalysis.lib.distances import capped_distance

DEFAULT_CUTOFFS = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
HEAVY_ONLY = "not name H* and not type H"

# Atoms superposed when the trajectory has to be fitted by this script (i.e. when
# the protein is not already aligned). Combined with --protein-selection; at least
# 3 atoms must match.
DEFAULT_ALIGN_SELECTION = "name CA"

# Asked before any calculation, because the answer changes how the ligand RMSD is
# measured (see the module docstring).
ALIGN_QUESTION = """\
------------------------------------------------------------------------------
  ALIGNMENT CHECK -- required before the analysis runs
------------------------------------------------------------------------------
  The ligand RMSD is only meaningful relative to the protein. If the trajectory
  has NOT been fitted, the whole complex rotates and translates in the box and
  that motion would dominate the RMSD.

  'yes' -> the trajectory is already fitted (e.g. gmx trjconv -fit rot+trans);
           the ligand RMSD is measured on the coordinates as they are.
  'no'  -> this script fits every frame onto the reference frame first
           (least-squares superposition of the protein CA atoms by default,
           see --align-selection) and measures the ligand RMSD after fitting.

  Contact probabilities and lifetimes are computed from the raw coordinates with
  the periodic box either way, so they are unaffected by this answer.
------------------------------------------------------------------------------"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Residue-wise protein-ligand contact analysis (data only, no plots).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Ligand can be given either as one or more residue names (-l/--ligand)
            or as a full MDAnalysis selection string (--ligand-selection).

            Lifetimes are measured in units of *analysed* frames, so the effective
            time step is (trajectory dt x stride).

            You are asked whether the protein is aligned in the trajectory before
            anything is computed. Answering 'no' makes the script fit each frame
            onto the reference frame itself before measuring the ligand RMSD;
            --protein-aligned yes|no answers it non-interactively.

            Resids come from the topology. A .tpr renumbers residues from 1, so use
            --resid-from original.pdb (or --resid-offset N) to report the numbering
            of your original structure instead.
            """),
    )
    p.add_argument("-s", "--topology", required=True,
                   help="Topology file: .tpr (best) or .gro/.pdb.")
    p.add_argument("-f", "--trajectory", required=True, nargs="+",
                   help="Trajectory file(s): .xtc / .trr. Multiple files are read "
                        "in order as one continuous trajectory.")

    lig = p.add_mutually_exclusive_group()
    lig.add_argument("-l", "--ligand", nargs="+", metavar="RESNAME",
                     help="Ligand residue name(s), e.g. -l LIG  or  -l LIG UNK. "
                          "Becomes the selection 'resname LIG UNK'.")
    lig.add_argument("--ligand-selection",
                     help="Full MDAnalysis selection for the ligand, used instead "
                          "of -l (e.g. \"segid HET and not protein\").")

    p.add_argument("--protein-selection", default="protein",
                   help="MDAnalysis selection for the protein side (default: 'protein').")
    p.add_argument("--cutoffs", nargs="+", type=float, default=DEFAULT_CUTOFFS,
                   metavar="A",
                   help="Contact cutoffs in Angstrom (default: %(default)s).")

    p.add_argument("--protein-aligned", choices=["yes", "no"], default=None,
                   help="Answer the alignment question without being prompted. "
                        "'yes' = the trajectory is already fitted, measure the "
                        "ligand RMSD as-is; 'no' = fit each frame onto the "
                        "reference frame first (superposing --align-selection) and "
                        "measure the ligand RMSD after fitting. Omit to be asked.")
    p.add_argument("--align-selection", default=DEFAULT_ALIGN_SELECTION,
                   help="Atoms superposed when the trajectory has to be fitted, "
                        "i.e. when the protein is not already aligned "
                        "(default: '%(default)s'). Combined with "
                        "--protein-selection. CA atoms are the usual choice; use "
                        "'backbone' to include N, C and O.")
    p.add_argument("--rmsd-ref-frame", type=int, default=None,
                   help="Trajectory frame index used as the ligand RMSD reference "
                        "(default: the first analysed frame). This is an index into "
                        "the FULL trajectory, independent of --start/--stop/--stride.")
    p.add_argument("--stride", type=int, default=1,
                   help="Analyse every Nth frame (default: 1 = all frames).")
    p.add_argument("--start", type=int, default=None,
                   help="First frame index to analyse (default: 0).")
    p.add_argument("--stop", type=int, default=None,
                   help="Stop before this frame index (default: end of trajectory).")
    resid = p.add_mutually_exclusive_group()
    resid.add_argument("--resid-offset", type=int, default=0, metavar="N",
                       help="Add N to every protein resid before reporting, to undo "
                            "the renumbering a .tpr applies (e.g. --resid-offset 20 "
                            "turns residue 1 into residue 21). Only correct when the "
                            "original numbering is contiguous.")
    resid.add_argument("--resid-from", metavar="STRUCTURE",
                       help="Take the protein resids (and segids) from this structure "
                            "file instead of the topology -- typically the .pdb the "
                            "system was built from. Handles numbering gaps and "
                            "per-chain numbering, unlike --resid-offset. The file must "
                            "match the protein selection residue for residue.")

    p.add_argument("-o", "--outdir", default="contacts_output",
                   help="Output directory (default: %(default)s).")
    p.add_argument("--name", default="contact_analysis",
                   help="Basename for the output files (default: %(default)s), giving "
                        "<name>.npz and <name>_structure.txt.")
    p.add_argument("--list-resnames", action="store_true",
                   help="Print the residue names present in the system and exit "
                        "(use to find the ligand name for -l).")

    args = p.parse_args(argv)

    if not args.list_resnames and not (args.ligand or args.ligand_selection):
        p.error("a ligand is required: give -l/--ligand RESNAME... or --ligand-selection")
    if args.stride < 1:
        p.error("--stride must be >= 1")
    if any(c <= 0 for c in args.cutoffs):
        p.error("--cutoffs must all be > 0")
    if args.rmsd_ref_frame is not None and args.rmsd_ref_frame < 0:
        p.error("--rmsd-ref-frame must be >= 0")

    return args


def ask_protein_aligned(preset=None):
    """Demand a yes/no answer on whether the protein is aligned in the trajectory.

    Returns True if the trajectory is already fitted (measure the ligand RMSD as
    it is), False if this script must fit it first. There is deliberately no
    default: an unfitted trajectory and a fitted one need different handling, and
    guessing wrong silently produces a ligand RMSD dominated by the tumbling of
    the whole complex.
    """
    if preset is not None:
        answer = preset == "yes"
        print(ALIGN_QUESTION)
        print(f"  --protein-aligned {preset}: "
              + ("treating the trajectory as already fitted."
                 if answer else
                 "the script will fit the trajectory itself."))
        return answer

    print(ALIGN_QUESTION)
    while True:
        try:
            ans = input("  Is the protein ALIGNED in this trajectory? [yes/no]: ")
        except EOFError:
            raise SystemExit(
                "\nNo answer available (stdin is closed). Re-run with "
                "--protein-aligned yes or --protein-aligned no.")
        ans = ans.strip().lower()
        if ans in ("y", "yes"):
            print("  -> protein reported as aligned; measuring the ligand RMSD on "
                  "the coordinates as they are.\n")
            return True
        if ans in ("n", "no"):
            print("  -> protein reported as NOT aligned; the script will fit every "
                  "frame onto the reference frame before measuring the ligand "
                  "RMSD.\n")
            return False
        print("     Please answer 'yes' or 'no' (Ctrl-C to quit).")


# ---------------------------------------------------------------------------
# residue numbering
# ---------------------------------------------------------------------------
def resids_from_structure(path, protein_selection, n_res, resnames, old_resids):
    """Read protein resids/segids from another structure file (e.g. the input .pdb).

    A .tpr renumbers residues from 1 across the whole system, so the resids it
    reports are not the numbering of the structure the system was built from. This
    reads them back from that structure. The residue count must match, and the
    residue names are checked, so a mismatched file is rejected rather than
    silently relabelling the data.
    """
    print(f"Reading residue numbering from: {path}")
    try:
        ref = mda.Universe(path)
    except Exception as e:
        raise ValueError(f"--resid-from: cannot read '{path}' ({e}).")

    sel = ref.select_atoms(f"({protein_selection}) and {HEAVY_ONLY}")
    if sel.n_atoms == 0:
        raise ValueError(
            f"--resid-from: selection '{protein_selection}' matched no heavy atoms "
            f"in '{path}'.")

    ref_res = sel.residues
    if ref_res.n_residues != n_res:
        raise ValueError(
            f"--resid-from: '{path}' has {ref_res.n_residues} protein residues but "
            f"the trajectory topology has {n_res}. The two must match residue for "
            f"residue; check that both use the same --protein-selection (and that "
            f"the file is the structure this system was built from).")

    new_resids = np.asarray(ref_res.resids)
    new_resnames = np.asarray(ref_res.resnames)
    try:
        new_segids = np.asarray(ref_res.segids)
    except Exception:
        new_segids = np.array([""] * n_res)

    n_mism = int(np.sum(np.asarray(resnames, dtype=str)
                        != np.asarray(new_resnames, dtype=str)))
    if n_mism:
        # Order, not just count, has to line up -- otherwise the new numbers would
        # be attached to the wrong residues.
        raise ValueError(
            f"--resid-from: {n_mism} of {n_res} residue names differ between the "
            f"topology and '{path}', so the residues are not in the same order. "
            f"Refusing to relabel; use a structure that matches the topology.")

    print(f"  resids remapped: topology {resids_span(old_resids)} -> "
          f"file {resids_span(new_resids)}")
    return new_resids, new_segids


def resids_span(resids):
    """Compact 'first-last' description of a resid array, for log messages."""
    if len(resids) == 0:
        return "(none)"
    return f"{int(np.min(resids))}-{int(np.max(resids))}"


# ---------------------------------------------------------------------------
# ligand RMSD helpers
# ---------------------------------------------------------------------------
def _goto_reference_frame(u, rmsd_ref_frame, start):
    """Move the trajectory to the RMSD reference frame and return its index.

    Default reference is the first analysed frame. An explicit --rmsd-ref-frame is
    an index into the full trajectory, so it stays meaningful regardless of
    --start/--stop/--stride.
    """
    n_traj = len(u.trajectory)
    if rmsd_ref_frame is None:
        frame = 0 if start is None else int(start)
        if frame >= n_traj:
            raise ValueError(f"--start {frame} is beyond the end of the trajectory "
                             f"({n_traj} frames).")
    else:
        frame = int(rmsd_ref_frame)
        if frame >= n_traj:
            raise ValueError(
                f"--rmsd-ref-frame {frame} is beyond the end of the trajectory "
                f"({n_traj} frames, valid indices 0-{n_traj - 1}).")
    u.trajectory[frame]
    return frame


def _fit_to_reference(mobile_pos, align_pos, ref_align_pos, ref_align_com):
    """Superpose this frame onto the reference and return the fitted `mobile_pos`.

    The rotation that best superposes `align_pos` (this frame's alignment atoms)
    onto `ref_align_pos` is computed once, then applied to `mobile_pos` (the
    ligand). Both groups are centred on their alignment-atom centroid first, so the
    result carries the protein's translation as well as its rotation -- exactly what
    'gmx trjconv -fit rot+trans' would have done to the trajectory beforehand.
    """
    com = align_pos.mean(axis=0)
    R, _ = rotation_matrix(align_pos - com, ref_align_pos - ref_align_com)
    return (mobile_pos - com) @ R.T + ref_align_com


def _rmsd_no_fit(pos, ref_pos):
    """Plain RMSD between two coordinate sets, atom by atom, with no superposition."""
    diff = pos - ref_pos
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def analyse(u, protein_selection, ligand_selection, cutoffs,
            start=None, stop=None, stride=1,
            protein_aligned=True, align_selection=DEFAULT_ALIGN_SELECTION,
            rmsd_ref_frame=None, resid_offset=0, resid_from=None):
    """Single pass over the trajectory. Returns a dict of results.

    protein_aligned: True if the trajectory is already fitted, so the ligand RMSD
    can be measured directly. False makes this function superpose `align_selection`
    onto the reference frame each frame and apply the same transform to the ligand
    before measuring, which is what makes the RMSD ligand motion relative to the
    protein rather than tumbling of the complex.
    """
    # Effective time step between analysed frames (ps). dt may be 0/unknown for
    # some topologies; guard against that.
    try:
        dt_ps = float(u.trajectory.dt) * stride
    except Exception:
        dt_ps = 0.0

    # Heavy atoms only (exclude hydrogens).
    protein = u.select_atoms(f"({protein_selection}) and {HEAVY_ONLY}")
    ligand = u.select_atoms(f"({ligand_selection}) and {HEAVY_ONLY}")

    if protein.n_atoms == 0:
        raise ValueError(f"No protein heavy atoms matched selection '{protein_selection}'.")
    if ligand.n_atoms == 0:
        raise ValueError(f"No ligand heavy atoms matched selection '{ligand_selection}'. "
                         f"Re-run with --list-resnames to see the available residue names.")

    print(f"Protein heavy atoms: {protein.n_atoms}")
    print(f"Ligand  heavy atoms: {ligand.n_atoms}")

    # --- Map each protein heavy atom to a contiguous residue index 0..Nres-1 ---
    protein_residues = protein.residues
    n_res = protein_residues.n_residues
    resids = protein_residues.resids
    resnames = protein_residues.resnames
    try:
        segids = protein_residues.segids
    except Exception:
        segids = np.array([""] * n_res)

    _, atom_local_resindex = np.unique(protein.resindices, return_inverse=True)

    print(f"Protein residues (with heavy atoms): {n_res}")

    # --- Residue numbering ------------------------------------------------------
    # The topology's own resids come first; --resid-from / --resid-offset then
    # restore the numbering of the structure the system was built from.
    resid_source = "topology"
    if resid_from:
        resids, segids = resids_from_structure(resid_from, protein_selection,
                                               n_res, resnames, resids)
        resid_source = resid_from
    elif resid_offset:
        resids = np.asarray(resids) + int(resid_offset)
        resid_source = f"topology + offset {resid_offset:+d}"
        print(f"Resid offset {resid_offset:+d} applied -> residues "
              f"{resids_span(resids)}")
    print(f"Residue numbering: {resid_source} ({resids_span(resids)})")

    cutoffs = np.asarray(cutoffs, dtype=float)
    n_cut = len(cutoffs)
    max_cutoff = float(cutoffs.max())

    # --- Ligand RMSD reference --------------------------------------------------
    # Taken from the first analysed frame unless a frame is named explicitly. The
    # positions are copied because MDAnalysis reuses its coordinate array as the
    # trajectory is iterated.
    align_group = None
    if not protein_aligned:
        align_group = u.select_atoms(f"({protein_selection}) and ({align_selection})")
        if align_group.n_atoms < 3:
            raise ValueError(
                f"Cannot fit the trajectory: selection '{protein_selection}' and "
                f"'{align_selection}' matched {align_group.n_atoms} atom(s), and a "
                f"least-squares superposition needs at least 3. Try "
                f"--align-selection backbone, or answer 'yes' to the alignment "
                f"question if the trajectory is in fact already fitted.")

    ref_frame = _goto_reference_frame(u, rmsd_ref_frame, start)
    ref_ligand_pos = ligand.positions.copy()
    ref_align_pos = align_group.positions.copy() if align_group is not None else None
    ref_align_com = ref_align_pos.mean(axis=0) if ref_align_pos is not None else None

    if protein_aligned:
        print(f"Ligand RMSD: reference = frame {ref_frame}, no fitting "
              f"(trajectory reported as already aligned).")
    else:
        print(f"Ligand RMSD: reference = frame {ref_frame}, fitting each frame on "
              f"{align_group.n_atoms} atoms ('{align_selection}') before measuring.")

    # --- Accumulators -----------------------------------------------------------
    # counts[c, r]      : number of frames residue r is in contact at cutoff c
    # num_events[c, r]  : number of distinct contact episodes (rising edges)
    # prev_contact[c, r]: whether r was in contact in the previous frame
    counts = np.zeros((n_cut, n_res), dtype=np.int64)
    num_events = np.zeros((n_cut, n_res), dtype=np.int64)
    prev_contact = np.zeros((n_cut, n_res), dtype=bool)

    rmsd_values = []        # ligand RMSD (A), one entry per analysed frame
    frame_indices = []      # trajectory frame index of each analysed frame

    n_frames = 0
    print(f"Analysing trajectory (start={start}, stop={stop}, stride={stride}) "
          f"at cutoffs {list(cutoffs)} A ...")
    for ts in u.trajectory[start:stop:stride]:
        n_frames += 1
        frame_indices.append(int(ts.frame))
        box = ts.dimensions  # PBC-aware distances

        # --- Ligand RMSD for this frame -----------------------------------------
        # Contacts below use the raw positions and the periodic box, so fitting the
        # ligand coordinates here cannot affect them.
        lig_pos = ligand.positions
        if align_group is not None:
            lig_pos = _fit_to_reference(lig_pos, align_group.positions,
                                        ref_align_pos, ref_align_com)
        rmsd_values.append(_rmsd_no_fit(lig_pos, ref_ligand_pos))

        pairs, dists = capped_distance(
            protein.positions, ligand.positions,
            max_cutoff=max_cutoff, box=box, return_distances=True,
        )

        # Boolean contact state for this frame: (n_cut, n_res)
        cur_contact = np.zeros((n_cut, n_res), dtype=bool)

        if len(pairs) > 0:
            pair_resindex = atom_local_resindex[pairs[:, 0]]
            for ci, cutoff in enumerate(cutoffs):
                in_cut = dists <= cutoff
                if np.any(in_cut):
                    contacted = np.unique(pair_resindex[in_cut])
                    cur_contact[ci, contacted] = True

        # Update accumulators.
        counts += cur_contact
        # Rising edge = in contact now, was not in contact previous frame.
        num_events += (cur_contact & ~prev_contact)
        prev_contact = cur_contact

        if n_frames % 100 == 0:
            print(f"  ...{n_frames} frames")

    if n_frames == 0:
        raise RuntimeError("No frames were analysed. Check --start/--stop/--stride.")

    # --- Derived metrics --------------------------------------------------------
    probabilities = counts / float(n_frames)                    # (n_cut, n_res) in [0,1]

    # Mean episode lifetime in frames = total contact frames / number of episodes.
    with np.errstate(divide="ignore", invalid="ignore"):
        lifetime_frames = np.where(num_events > 0, counts / num_events, 0.0)
    lifetime_ps = lifetime_frames * dt_ps                       # 0 if dt unknown

    # Weighted lifetime = log(appearances + 1) * lifetime.
    # Computed on the frame-based lifetime; multiply by dt_ps for a ps version.
    weight = np.log(num_events + 1.0)
    weighted_lifetime_frames = weight * lifetime_frames
    weighted_lifetime_ps = weight * lifetime_ps

    # --- Ligand RMSD ------------------------------------------------------------
    ligand_rmsd = np.asarray(rmsd_values, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    times_ps = np.arange(n_frames, dtype=float) * dt_ps
    rmsd_mean = float(ligand_rmsd.mean())
    rmsd_std = float(ligand_rmsd.std())
    rmsd_min = float(ligand_rmsd.min())
    rmsd_max = float(ligand_rmsd.max())

    print(f"Done. {n_frames} frames analysed. dt(effective) = {dt_ps:g} ps/frame.")
    if dt_ps == 0.0:
        print("  [warn] trajectory dt is 0/unknown: the *_ps arrays are all zero. "
              "Use the *_frames arrays instead.")

    print(f"Ligand RMSD vs frame {ref_frame} ({'fitted here' if align_group is not None else 'no fitting'}):")
    print(f"  mean = {rmsd_mean:.3f} A   sd = {rmsd_std:.3f} A   "
          f"min = {rmsd_min:.3f} A   max = {rmsd_max:.3f} A")

    return {
        "probabilities": probabilities,
        "contact_frames": counts,
        "num_events": num_events,
        "lifetime_frames": lifetime_frames,
        "lifetime_ps": lifetime_ps,
        "weighted_lifetime_frames": weighted_lifetime_frames,
        "weighted_lifetime_ps": weighted_lifetime_ps,
        "cutoffs": cutoffs,
        "resids": resids,
        "resnames": resnames,
        "segids": segids,
        "n_frames": n_frames,
        "dt_ps": dt_ps,
        "n_protein_atoms": protein.n_atoms,
        "n_ligand_atoms": ligand.n_atoms,
        # --- ligand RMSD ---
        "ligand_rmsd": ligand_rmsd,
        "ligand_rmsd_mean": rmsd_mean,
        "ligand_rmsd_std": rmsd_std,
        "ligand_rmsd_min": rmsd_min,
        "ligand_rmsd_max": rmsd_max,
        "rmsd_ref_frame": ref_frame,
        "frame_indices": frame_indices,
        "times_ps": times_ps,
        "protein_aligned_input": bool(protein_aligned),
        "fitted_by_script": align_group is not None,
        "align_selection": align_selection if align_group is not None else "",
        "n_align_atoms": align_group.n_atoms if align_group is not None else 0,
        "resid_source": resid_source,
        "resid_offset": int(resid_offset),
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
# Description of every array written to the .npz, used both to build the
# structure text file and to keep that file in sync with what is saved.
ARRAY_DOC = [
    ("probabilities", "(n_cutoffs, n_res)", "float64",
     "Contact probability: fraction of analysed frames in which the residue was in "
     "contact. In [0, 1]. Equals contact_frames / n_frames."),
    ("contact_frames", "(n_cutoffs, n_res)", "int64",
     "Raw number of analysed frames in which the residue was in contact."),
    ("num_events", "(n_cutoffs, n_res)", "int64",
     "Number of appearances: distinct contact episodes, counted as rising edges "
     "(not-in-contact in the previous frame -> in-contact in this frame). A residue "
     "already in contact in the first analysed frame counts as one episode."),
    ("lifetime_frames", "(n_cutoffs, n_res)", "float64",
     "Mean contact episode duration in analysed frames = contact_frames / num_events. "
     "Exactly 0 where num_events == 0 (never in contact)."),
    ("lifetime_ps", "(n_cutoffs, n_res)", "float64",
     "Same as lifetime_frames but in picoseconds = lifetime_frames * dt_ps. All zero "
     "if dt_ps is 0 (unknown trajectory dt)."),
    ("weighted_lifetime_frames", "(n_cutoffs, n_res)", "float64",
     "log(num_events + 1) * lifetime_frames. Ranks contacts that recur many times "
     "above contacts that are long-lived but rare. Units: frames."),
    ("weighted_lifetime_ps", "(n_cutoffs, n_res)", "float64",
     "log(num_events + 1) * lifetime_ps. Same quantity in picoseconds."),
    ("ligand_rmsd", "(n_frames,)", "float64",
     "Ligand RMSD in Angstrom for each analysed frame, measured over the ligand "
     "heavy atoms against the reference frame (rmsd_ref_frame). If the trajectory "
     "was reported as not aligned, each frame was first superposed on the reference "
     "using align_selection and the same transform applied to the ligand, so this is "
     "ligand motion relative to the protein rather than tumbling of the complex. "
     "Element i corresponds to frame_indices[i] / times_ps[i]."),
    ("ligand_rmsd_mean", "scalar", "float",
     "Mean of ligand_rmsd over all analysed frames, in Angstrom."),
    ("ligand_rmsd_std", "scalar", "float",
     "Standard deviation of ligand_rmsd, in Angstrom."),
    ("ligand_rmsd_min", "scalar", "float", "Smallest value in ligand_rmsd (Angstrom)."),
    ("ligand_rmsd_max", "scalar", "float", "Largest value in ligand_rmsd (Angstrom)."),
    ("rmsd_ref_frame", "scalar", "int",
     "Index (into the full trajectory) of the frame used as the RMSD reference. The "
     "first analysed frame unless --rmsd-ref-frame was given, so ligand_rmsd is 0 at "
     "that frame by construction when it is also an analysed frame."),
    ("frame_indices", "(n_frames,)", "int64",
     "Index in the original trajectory of each analysed frame, so the analysed "
     "subset can be mapped back after --start/--stop/--stride."),
    ("times_ps", "(n_frames,)", "float64",
     "Time of each analysed frame in ps, relative to the first analysed frame "
     "(= arange(n_frames) * dt_ps). All zero if dt_ps is 0."),
    ("protein_aligned_input", "scalar", "bool",
     "The answer given to the alignment question: True = the trajectory was reported "
     "as already fitted, False = it was reported as not fitted."),
    ("fitted_by_script", "scalar", "bool",
     "True if this script superposed the frames itself before measuring the ligand "
     "RMSD (i.e. the protein was reported as NOT aligned). The opposite of "
     "protein_aligned_input; stored explicitly so the RMSD can be interpreted "
     "without inference."),
    ("align_selection", "scalar", "str",
     "The selection superposed when fitting, combined with protein_selection. Empty "
     "if no fitting was done."),
    ("n_align_atoms", "scalar", "int",
     "Number of atoms used for the superposition. 0 if no fitting was done."),
    ("cutoffs", "(n_cutoffs,)", "float64",
     "The contact cutoffs in Angstrom, in the same order as axis 0 of every metric "
     "array above."),
    ("resids", "(n_res,)", "int",
     "Residue number of each protein residue, in the same order as axis 1 of every "
     "metric array above. These are the numbers reported everywhere downstream, so "
     "they follow resid_source: the topology's own numbering, that numbering shifted "
     "by --resid-offset, or the numbering read from --resid-from."),
    ("resnames", "(n_res,)", "str",
     "Residue name of each protein residue (e.g. ALA), aligned with resids."),
    ("segids", "(n_res,)", "str",
     "Segment/chain id of each protein residue, aligned with resids. May be empty "
     "strings if the topology carries no segid information. (segid, resid) together "
     "are the key used to align residues across two runs."),
    ("resid_source", "scalar", "str",
     "Where the resids came from: 'topology', 'topology + offset N', or the path "
     "given to --resid-from. Recorded because a .tpr renumbers residues from 1, so "
     "the same protein can carry different resids in different runs."),
    ("resid_offset", "scalar", "int",
     "The --resid-offset value added to the topology resids (0 if none)."),
    ("n_frames", "scalar", "int",
     "Number of frames actually analysed (after start/stop/stride)."),
    ("dt_ps", "scalar", "float",
     "Effective time between analysed frames in ps = trajectory dt * stride. 0 if the "
     "trajectory dt was unknown."),
    ("n_protein_atoms", "scalar", "int",
     "Number of protein heavy atoms used."),
    ("n_ligand_atoms", "scalar", "int",
     "Number of ligand heavy atoms used."),
    ("topology", "scalar", "str",
     "Path to the topology file this run used (provenance)."),
    ("trajectory", "(n_traj_files,)", "str",
     "Path(s) to the trajectory file(s) this run used (provenance)."),
    ("protein_selection", "scalar", "str",
     "The protein selection string, before the heavy-atom filter was appended."),
    ("ligand_selection", "scalar", "str",
     "The ligand selection string, before the heavy-atom filter was appended."),
    ("heavy_atom_filter", "scalar", "str",
     "The heavy-atom filter appended to both selections."),
    ("stride", "scalar", "int", "The --stride value used."),
    ("start", "scalar", "int", "The --start frame index used (-1 means 'not set')."),
    ("stop", "scalar", "int", "The --stop frame index used (-1 means 'not set')."),
]


def save_npz(path, res, args, ligand_selection):
    """Write every result array plus the run's provenance to one .npz."""
    np.savez(
        path,
        probabilities=res["probabilities"],
        contact_frames=res["contact_frames"],
        num_events=res["num_events"],
        lifetime_frames=res["lifetime_frames"],
        lifetime_ps=res["lifetime_ps"],
        weighted_lifetime_frames=res["weighted_lifetime_frames"],
        weighted_lifetime_ps=res["weighted_lifetime_ps"],
        # --- ligand RMSD ---
        ligand_rmsd=res["ligand_rmsd"],
        ligand_rmsd_mean=res["ligand_rmsd_mean"],
        ligand_rmsd_std=res["ligand_rmsd_std"],
        ligand_rmsd_min=res["ligand_rmsd_min"],
        ligand_rmsd_max=res["ligand_rmsd_max"],
        rmsd_ref_frame=res["rmsd_ref_frame"],
        frame_indices=res["frame_indices"],
        times_ps=res["times_ps"],
        protein_aligned_input=res["protein_aligned_input"],
        fitted_by_script=res["fitted_by_script"],
        align_selection=res["align_selection"],
        n_align_atoms=res["n_align_atoms"],
        cutoffs=res["cutoffs"],
        resids=res["resids"],
        resnames=res["resnames"],
        segids=res["segids"],
        resid_source=res["resid_source"],
        resid_offset=res["resid_offset"],
        n_frames=res["n_frames"],
        dt_ps=res["dt_ps"],
        n_protein_atoms=res["n_protein_atoms"],
        n_ligand_atoms=res["n_ligand_atoms"],
        # --- provenance: what produced this file ---
        topology=args.topology,
        trajectory=np.array(args.trajectory, dtype=object).astype(str),
        protein_selection=args.protein_selection,
        ligand_selection=ligand_selection,
        heavy_atom_filter=HEAVY_ONLY,
        stride=args.stride,
        start=-1 if args.start is None else args.start,
        stop=-1 if args.stop is None else args.stop,
    )


def write_structure_txt(path, npz_path, res, args, ligand_selection):
    """Write a human-readable description of the .npz produced by this run."""
    n_cut = len(res["cutoffs"])
    n_res = len(res["resids"])
    wrap = textwrap.TextWrapper(width=78, initial_indent=" " * 8,
                                subsequent_indent=" " * 8)

    lines = []
    lines.append("=" * 78)
    lines.append(f"STRUCTURE OF {os.path.basename(npz_path)}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Produced by residue_ligand_contacts.py -- residue-wise protein-ligand")
    lines.append("contact analysis of a GROMACS trajectory (heavy atoms only, PBC-aware).")
    lines.append("")
    lines.append("This run:")
    lines.append(f"  topology          : {args.topology}")
    lines.append(f"  trajectory        : {', '.join(args.trajectory)}")
    lines.append(f"  protein selection : {args.protein_selection}")
    lines.append(f"  ligand selection  : {ligand_selection}")
    lines.append(f"  heavy-atom filter : {HEAVY_ONLY}")
    lines.append(f"  frames analysed   : n_frames = {res['n_frames']} "
                 f"(start={args.start}, stop={args.stop}, stride={args.stride})")
    lines.append(f"  effective dt      : dt_ps = {res['dt_ps']:g} ps per analysed frame")
    lines.append(f"  cutoffs (A)       : n_cutoffs = {n_cut} -> "
                 f"{', '.join(f'{c:g}' for c in res['cutoffs'])}")
    lines.append(f"  protein residues  : n_res = {n_res}")
    lines.append(f"  residue numbering : {res['resid_source']} "
                 f"(resids {resids_span(res['resids'])})")
    lines.append(f"  protein aligned   : "
                 f"{'yes (reported by the user)' if res['protein_aligned_input'] else 'no (reported by the user)'}")
    if res["fitted_by_script"]:
        lines.append(f"  fitting applied   : yes -- each frame superposed on frame "
                     f"{res['rmsd_ref_frame']} using {res['n_align_atoms']} atoms "
                     f"('{res['align_selection']}') before the ligand RMSD")
    else:
        lines.append(f"  fitting applied   : no -- ligand RMSD measured on the "
                     f"coordinates as they are")
    lines.append(f"  ligand RMSD       : reference frame {res['rmsd_ref_frame']}, "
                 f"mean = {res['ligand_rmsd_mean']:.3f} A, "
                 f"sd = {res['ligand_rmsd_std']:.3f} A, "
                 f"range {res['ligand_rmsd_min']:.3f}-{res['ligand_rmsd_max']:.3f} A")
    lines.append("")
    lines.append("-" * 78)
    lines.append("HOW TO LOAD")
    lines.append("-" * 78)
    lines.append("")
    lines.append("    import numpy as np")
    lines.append(f"    d = np.load(\"{os.path.basename(npz_path)}\", allow_pickle=True)")
    lines.append("    print(d.files)                    # list of keys")
    lines.append("    prob = d[\"probabilities\"]         # (n_cutoffs, n_res)")
    lines.append("")
    lines.append("Every metric array is 2-D and indexed [cutoff_index, residue_index]:")
    lines.append("")
    lines.append("  * axis 0 (length n_cutoffs) follows the order of the 'cutoffs' array.")
    lines.append("    e.g. to get the 4 A slice:")
    lines.append("        ci = int(np.where(d[\"cutoffs\"] == 4.0)[0][0])")
    lines.append("        prob_4A = d[\"probabilities\"][ci]        # (n_res,)")
    lines.append("")
    lines.append("  * axis 1 (length n_res) follows the order of the 'resids' /")
    lines.append("    'resnames' / 'segids' arrays. Residue r is labelled")
    lines.append("        f\"{d['resnames'][r]}{d['resids'][r]}\"")
    lines.append("    and its identity across two different runs is the pair")
    lines.append("        (d['segids'][r], d['resids'][r])")
    lines.append("")
    lines.append("The ligand RMSD is per FRAME, not per residue:")
    lines.append("")
    lines.append("    rmsd = d[\"ligand_rmsd\"]            # (n_frames,), Angstrom")
    lines.append("    t    = d[\"times_ps\"]               # (n_frames,), ps")
    lines.append("    print(float(d[\"ligand_rmsd_mean\"]))  # the reported average")
    lines.append("")
    lines.append("Scalars are 0-d arrays: use float(d[\"dt_ps\"]) / int(d[\"n_frames\"]).")
    lines.append("")
    lines.append("-" * 78)
    lines.append("ARRAYS")
    lines.append("-" * 78)
    for key, shape, dtype, desc in ARRAY_DOC:
        actual = shape
        if shape == "(n_cutoffs, n_res)":
            actual = f"(n_cutoffs, n_res) = ({n_cut}, {n_res})"
        elif shape == "(n_cutoffs,)":
            actual = f"(n_cutoffs,) = ({n_cut},)"
        elif shape == "(n_res,)":
            actual = f"(n_res,) = ({n_res},)"
        elif shape == "(n_frames,)":
            actual = f"(n_frames,) = ({res['n_frames']},)"
        elif shape == "(n_traj_files,)":
            actual = f"(n_traj_files,) = ({len(args.trajectory)},)"
        lines.append("")
        lines.append(f"  {key}")
        lines.append(f"        shape: {actual}   dtype: {dtype}")
        lines.append(wrap.fill(desc))
    lines.append("")
    lines.append("-" * 78)
    lines.append("DEFINITIONS")
    lines.append("-" * 78)
    lines.append("")
    for desc in [
        "A residue is 'in contact' in a given frame at a given cutoff if ANY of its "
        "heavy atoms lies within that cutoff of ANY ligand heavy atom. Distances are "
        "computed with MDAnalysis capped_distance using the per-frame periodic box, "
        "so contacts across periodic images are handled correctly.",
        "Hydrogens are excluded from both the protein and the ligand side, so all "
        "cutoffs refer to heavy-atom to heavy-atom distances.",
        "All cutoffs come from a single trajectory pass, so the arrays are strictly "
        "nested: a residue in contact at 3 A is necessarily in contact at 4 A and "
        "above. Probability therefore increases monotonically with cutoff.",
        "Lifetimes are measured in units of ANALYSED frames. With stride > 1, one "
        "analysed frame spans (trajectory dt * stride) ps, which is why dt_ps is "
        "stored: it is the only correct conversion factor for this file. Comparing "
        "lifetimes between two runs saved at different dt should use the *_ps arrays.",
        "Because episodes are counted as rising edges, a contact that flickers "
        "off for a single frame is counted as two episodes. There is no smoothing or "
        "minimum-episode-length filter.",
        "The ligand RMSD is the root-mean-square deviation of the ligand HEAVY atoms "
        "from their positions in the reference frame, atom by atom, with no "
        "superposition of the ligand onto itself. It therefore measures how far the "
        "ligand has moved AND how much it has changed conformation -- it is not an "
        "internal-conformation RMSD.",
        "Whether that number is meaningful depends on the alignment. If the "
        "trajectory was reported as already fitted (protein_aligned_input = True) it "
        "is taken at face value. If it was reported as not fitted "
        "(fitted_by_script = True) each frame was superposed on the reference frame "
        "using align_selection, and the same rotation and translation applied to the "
        "ligand, so that the residual motion is the ligand's relative to the protein. "
        "A trajectory that is in fact unfitted but was declared aligned will give an "
        "RMSD dominated by the tumbling of the whole complex.",
        "Contacts are computed from the raw coordinates with the per-frame periodic "
        "box in both cases; no fitting is applied to them, so the contact metrics do "
        "not depend on the alignment answer.",
        "Resids are whatever resid_source says. A GROMACS .tpr renumbers residues "
        "from 1 over the whole system, so resids taken from a .tpr generally do NOT "
        "match the numbering of the PDB the system was built from; --resid-from or "
        "--resid-offset restores it. Two runs can only be compared if they use the "
        "same numbering.",
    ]:
        lines.append(wrap.fill(desc).lstrip())
        lines.append("")
    lines.append("=" * 78)

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)

    print(f"Loading:\n  topology   = {args.topology}\n"
          f"  trajectory = {', '.join(args.trajectory)}")
    traj = args.trajectory[0] if len(args.trajectory) == 1 else args.trajectory
    u = mda.Universe(args.topology, traj)

    if args.list_resnames:
        print("\nResidue names present in the system:")
        for name in sorted(set(u.atoms.resnames)):
            n = len(u.select_atoms(f"resname {name}").residues)
            print(f"  {name:<8} ({n} residue{'s' if n != 1 else ''})")
        return 0

    ligand_selection = (args.ligand_selection if args.ligand_selection
                        else "resname " + " ".join(args.ligand))

    # Demanded before any calculation: the answer decides whether the ligand RMSD is
    # measured as-is or after this script fits the trajectory itself.
    protein_aligned = ask_protein_aligned(args.protein_aligned)

    res = analyse(u, args.protein_selection, ligand_selection, args.cutoffs,
                  start=args.start, stop=args.stop, stride=args.stride,
                  protein_aligned=protein_aligned,
                  align_selection=args.align_selection,
                  rmsd_ref_frame=args.rmsd_ref_frame,
                  resid_offset=args.resid_offset,
                  resid_from=args.resid_from)

    os.makedirs(args.outdir, exist_ok=True)
    npz_path = os.path.join(args.outdir, f"{args.name}.npz")
    txt_path = os.path.join(args.outdir, f"{args.name}_structure.txt")

    save_npz(npz_path, res, args, ligand_selection)
    print(f"Saved data      -> {npz_path}")
    write_structure_txt(txt_path, npz_path, res, args, ligand_selection)
    print(f"Saved structure -> {txt_path}")

    print(f"\nAverage ligand RMSD = {res['ligand_rmsd_mean']:.3f} A "
          f"(sd {res['ligand_rmsd_std']:.3f}, reference frame "
          f"{res['rmsd_ref_frame']}, {res['n_frames']} frames)")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as err:
        # Selection / numbering / reference-frame problems: actionable, so report
        # them plainly rather than with a traceback.
        print(f"\nERROR: {err}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
