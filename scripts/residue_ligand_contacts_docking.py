#!/usr/bin/env python
"""
Residue-wise protein-ligand contact analysis from DOCKING poses.

The lighter, trajectory-free counterpart of residue_ligand_contacts.py. Instead of
one trajectory it reads:

    * one receptor structure (.pdb), held fixed, and
    * N individual ligand .pdb files, each one docked pose of the SAME ligand.

Each pose plays the role a frame plays in the trajectory script, so the outputs are
the same arrays with the same names and the same shapes, and the resulting .npz can
be fed straight to compare_contacts.py.

For every receptor residue, and for each requested cutoff (default 3, 4, 5, 6, 7,
8 Angstrom), this computes:

  1. contact probability  -- fraction of POSES in which any heavy atom of the
                             residue lies within the cutoff of any ligand heavy
                             atom. A value in [0, 1]. This is the main result.
  2. number of appearances -- number of poses in which the residue is contacted.
  3. contact lifetime      -- 1.0 where the residue is contacted in at least one
                             pose, 0.0 otherwise (see 'POSES ARE NOT FRAMES').
  4. weighted lifetime     -- log(appearances + 1) * lifetime, i.e. a compressed
                             count of how many poses contact the residue.

and, additionally:

  5. ligand RMSD           -- per-pose RMSD of the ligand heavy atoms against a
                             reference pose, in Angstrom, plus its mean. Because
                             every pose is docked into the same fixed receptor
                             frame, this is already ligand displacement relative
                             to the protein: there is no trajectory to fit and no
                             alignment question to answer.
  6. closest approach      -- per residue, the smallest receptor-heavy-atom to
                             ligand-heavy-atom distance seen in any pose, capped
                             at the largest cutoff.

Hydrogens are ignored throughout (heavy atoms only).

ALL LIGAND FILES MUST BE THE SAME MOLECULE. Before anything is computed, every
ligand file is checked against the first one: same number of heavy atoms, same
atom names, same elements and same residue name(s), in the same order. If any file
differs the script reports which one and how, and EXITS WITHOUT COMPUTING
ANYTHING. This is deliberate and cannot be overridden -- averaging contacts over
poses of different molecules would silently produce a meaningless profile, and the
per-pose RMSD compares coordinates atom by atom, which requires a common atom
order.

POSES ARE NOT FRAMES. Docking poses are an unordered ensemble of independent
samples, not a time series: reordering the input files must not change any result.
So the episode-based quantities are defined per pose rather than by tracking
contacts across consecutive files -- each contacting pose is its own episode
(num_events = number of contacting poses) and one episode lasts exactly one pose
(lifetime = 1). Nothing here counts as kinetics, there is no dt, and lifetime_ps /
weighted_lifetime_ps are all zero. Use the probability, the appearance count and
the weighted lifetime; if you need real lifetimes, run a trajectory through
residue_ligand_contacts.py instead.

NO PERIODIC BOX. Docked poses come with no meaningful unit cell, so distances are
plain Euclidean (no PBC wrapping). A receptor .pdb carrying a CRYST1 record does
not change this.

Residue numbering comes from the receptor .pdb, which normally already carries the
numbering you want -- unlike a GROMACS .tpr. --resid-from / --resid-offset are
provided anyway for the case where it does not.

This script produces DATA ONLY -- no plots. Two files are written:

    <outdir>/<name>.npz            all metric arrays + residue metadata
    <outdir>/<name>_structure.txt  human-readable description of that .npz

Requirements:
    pip install MDAnalysis numpy

Usage:
    # 20 poses of one ligand against one receptor
    python residue_ligand_contacts_docking.py -r receptor.pdb -L poses/*.pdb

    # wildcards are expanded by the script, so this works in PowerShell too
    python residue_ligand_contacts_docking.py -r receptor.pdb `
        -L "docked/ligA_pose*.pdb" -o ligA_out --name ligA

    # RMSD measured against the crystallographic pose instead of the first file
    python residue_ligand_contacts_docking.py -r receptor.pdb -L poses/*.pdb \
        --rmsd-ref-file crystal_ligand.pdb

    # check the pose set is usable, then stop
    python residue_ligand_contacts_docking.py -r receptor.pdb -L poses/*.pdb \
        --check-only

    # the ligand file holds more than the ligand
    python residue_ligand_contacts_docking.py -r receptor.pdb -L poses/*.pdb \
        --ligand-selection "resname LIG"

    python residue_ligand_contacts_docking.py -r receptor.pdb --list-resnames
        (print the residue names in the receptor)
"""

import argparse
import glob
import os
import sys
import textwrap

import numpy as np

import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

DEFAULT_CUTOFFS = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
HEAVY_ONLY = "not name H* and not type H"

# Docked poses have no unit cell, so distances are plain Euclidean. Recorded in the
# .npz so a consumer never has to guess whether PBC was applied.
USE_PBC = False


class LigandMismatch(Exception):
    """Raised when the ligand files are not all the same molecule."""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Residue-wise receptor-ligand contact analysis from docking "
                    "poses (data only, no plots).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Each ligand .pdb is one docked pose of the SAME ligand, and plays the
            role a trajectory frame plays in residue_ligand_contacts.py. The
            contact probability is therefore the fraction of POSES in contact.

            All ligand files are checked to be the same molecule (atom count,
            atom names, elements, residue names, in the same order) before
            anything is computed. A mismatch stops the run.

            Poses are an unordered ensemble, not a time series: there is no dt, no
            kinetics, and the *_ps arrays are all zero. See --help output of
            residue_ligand_contacts.py for the trajectory version.

            Wildcards in -L are expanded by the script, so quoted patterns work on
            Windows PowerShell as well as on shells that expand them themselves.
            """),
    )
    p.add_argument("-r", "--receptor", required=True, metavar="PDB",
                   help="Receptor structure: .pdb (or any format MDAnalysis reads). "
                        "Held fixed for every pose.")
    p.add_argument("-L", "--ligands", nargs="+", default=None, metavar="PDB",
                   help="One .pdb per docked pose of the same ligand. Accepts many "
                        "files and/or wildcard patterns (e.g. -L poses/*.pdb or "
                        "-L \"poses/pose_*.pdb\").")

    p.add_argument("--ligand-selection", default="all",
                   help="MDAnalysis selection applied inside each ligand file "
                        "(default: '%(default)s', i.e. the whole file). Use e.g. "
                        "\"resname LIG\" if the pose files carry more than the ligand.")
    p.add_argument("--protein-selection", default="protein",
                   help="MDAnalysis selection for the receptor side (default: "
                        "'%(default)s').")
    p.add_argument("--cutoffs", nargs="+", type=float, default=DEFAULT_CUTOFFS,
                   metavar="A",
                   help="Contact cutoffs in Angstrom (default: %(default)s).")

    ref = p.add_mutually_exclusive_group()
    ref.add_argument("--rmsd-ref-pose", type=int, default=None, metavar="N",
                     help="Index (0-based, into the sorted pose list) of the pose "
                          "used as the ligand-RMSD reference (default: 0, the first "
                          "pose).")
    ref.add_argument("--rmsd-ref-file", metavar="PDB",
                     help="Measure the ligand RMSD against this structure instead of "
                          "one of the poses -- typically the crystallographic ligand. "
                          "It must pass the same identity check as the poses.")

    resid = p.add_mutually_exclusive_group()
    resid.add_argument("--resid-offset", type=int, default=0, metavar="N",
                       help="Add N to every receptor resid before reporting. Rarely "
                            "needed for a .pdb, which normally already carries the "
                            "numbering you want.")
    resid.add_argument("--resid-from", metavar="STRUCTURE",
                       help="Take the receptor resids (and segids) from this structure "
                            "file instead of the receptor itself. Must match the "
                            "protein selection residue for residue.")

    p.add_argument("--no-sort", action="store_true",
                   help="Keep the ligand files in the order given instead of sorting "
                        "them by name. Affects only labels and the default RMSD "
                        "reference: no metric depends on pose order.")
    p.add_argument("-o", "--outdir", default="docking_contacts_output",
                   help="Output directory (default: %(default)s).")
    p.add_argument("--name", default="docking_contact_analysis",
                   help="Basename for the output files (default: %(default)s), giving "
                        "<name>.npz and <name>_structure.txt.")
    p.add_argument("--check-only", action="store_true",
                   help="Run the ligand identity check and report the pose set, then "
                        "exit without computing contacts or writing anything.")
    p.add_argument("--list-resnames", action="store_true",
                   help="Print the residue names present in the receptor and exit "
                        "(use to find the ligand name for --ligand-selection).")

    args = p.parse_args(argv)

    if not args.list_resnames and not args.ligands:
        p.error("at least one ligand pose is required: give -L/--ligands FILE...")
    if any(c <= 0 for c in args.cutoffs):
        p.error("--cutoffs must all be > 0")
    if len(set(args.cutoffs)) != len(args.cutoffs):
        p.error("--cutoffs must not contain duplicate values")
    if args.rmsd_ref_pose is not None and args.rmsd_ref_pose < 0:
        p.error("--rmsd-ref-pose must be >= 0")

    return args


def expand_ligand_paths(patterns, sort=True):
    """Turn the -L arguments into a de-duplicated list of existing files.

    Each argument may be a plain path or a wildcard pattern. PowerShell does not
    expand wildcards for external programs, so a pattern would otherwise arrive
    here as a literal string; expanding here makes the same command line work on
    every shell.
    """
    paths, missing = [], []
    for pat in patterns:
        if any(ch in pat for ch in "*?[") :
            hits = glob.glob(pat)
            if not hits:
                missing.append(f"{pat} (pattern matched no files)")
            paths.extend(hits)
        elif os.path.isfile(pat):
            paths.append(pat)
        else:
            missing.append(f"{pat} (no such file)")

    if missing:
        raise ValueError("cannot read the ligand pose(s):\n  "
                         + "\n  ".join(missing))

    # De-duplicate while keeping first-seen order: overlapping patterns are easy to
    # write by accident, and a repeated pose would silently double its own weight.
    seen, unique = set(), []
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    n_dup = len(paths) - len(unique)
    if n_dup:
        print(f"  [warn] {n_dup} duplicate pose path(s) ignored.")

    if not unique:
        raise ValueError("no ligand pose files found.")
    # Sorted by default so pose order (and therefore the labels and the default RMSD
    # reference) is reproducible rather than dependent on shell glob order.
    return sorted(unique) if sort else unique


# ---------------------------------------------------------------------------
# ligand identity check
# ---------------------------------------------------------------------------
def _atom_signature(ag):
    """Per-atom identity of a ligand selection: (name, element, resname) in order.

    Elements fall back to MDAnalysis 'types' and then to '' , because a .pdb written
    by a docking program does not always carry the element column.
    """
    names = [str(x) for x in ag.names]
    resnames = [str(x) for x in ag.resnames]
    try:
        elements = [str(x) for x in ag.elements]
    except Exception:
        try:
            elements = [str(x) for x in ag.types]
        except Exception:
            elements = [""] * ag.n_atoms
    return list(zip(names, elements, resnames))


def _describe_mismatch(ref_sig, sig, ref_path, path):
    """Explain the first difference between two ligand signatures."""
    if len(ref_sig) != len(sig):
        return (f"different number of heavy atoms: "
                f"{os.path.basename(ref_path)} has {len(ref_sig)}, "
                f"{os.path.basename(path)} has {len(sig)}")

    ref_names = [s[0] for s in ref_sig]
    names = [s[0] for s in sig]
    if sorted(ref_names) == sorted(names) and ref_names != names:
        # Same atoms, different order. Not silently reordered: the per-pose RMSD is
        # computed atom by atom, so the order is part of the data.
        first = next(i for i, (a, b) in enumerate(zip(ref_names, names)) if a != b)
        return (f"same atoms but in a different order (first difference at atom "
                f"{first + 1}: '{ref_names[first]}' vs '{names[first]}'). Write the "
                f"poses with a consistent atom order -- they are not reordered here, "
                f"because the per-pose RMSD is measured atom by atom")

    for i, (a, b) in enumerate(zip(ref_sig, sig)):
        if a != b:
            fields = []
            if a[0] != b[0]:
                fields.append(f"name '{a[0]}' vs '{b[0]}'")
            if a[1] != b[1]:
                fields.append(f"element '{a[1]}' vs '{b[1]}'")
            if a[2] != b[2]:
                fields.append(f"resname '{a[2]}' vs '{b[2]}'")
            return f"atom {i + 1} differs: " + ", ".join(fields)
    return "signatures differ"          # unreachable in practice


def load_poses(paths, ligand_selection, extra=None):
    """Read every pose, verify they are all the same molecule, return coordinates.

    Returns (positions, signature, n_extra_universes) where `positions` is a
    (n_poses, n_atoms, 3) float array of ligand heavy-atom coordinates in the order
    given, and `signature` is the shared per-atom identity.

    Raises LigandMismatch if any file is a different molecule from the first. This
    is the check the module docstring promises: it runs before any contact is
    computed and has no override, because averaging contacts over poses of
    different molecules would produce a meaningless profile.
    """
    all_paths = list(paths) + ([extra] if extra else [])
    ref_sig, ref_path = None, None
    coords = []

    print(f"Reading {len(paths)} ligand pose(s)"
          + (f" + reference file '{extra}'" if extra else "") + " ...")
    for i, path in enumerate(all_paths):
        try:
            u = mda.Universe(path)
        except Exception as e:
            raise ValueError(f"cannot read ligand file '{path}' ({e}).")

        ag = u.select_atoms(f"({ligand_selection}) and {HEAVY_ONLY}")
        if ag.n_atoms == 0:
            raise ValueError(
                f"ligand selection '{ligand_selection}' matched no heavy atoms in "
                f"'{path}'. Check --ligand-selection (default 'all' takes the whole "
                f"file); a file of hydrogens only would also do this.")

        sig = _atom_signature(ag)
        if ref_sig is None:
            ref_sig, ref_path = sig, path
        elif sig != ref_sig:
            raise LigandMismatch(
                f"the ligand files are not all the same molecule.\n"
                f"  reference : {ref_path}\n"
                f"  offending : {path}\n"
                f"  problem   : {_describe_mismatch(ref_sig, sig, ref_path, path)}\n"
                f"  All poses must be the same ligand with the same atom names, "
                f"elements and residue names in the same order. Nothing was "
                f"computed.")

        coords.append(ag.positions.copy())
        if (i + 1) % 100 == 0:
            print(f"  ...{i + 1} files")

    return np.asarray(coords, dtype=float), ref_sig, len(all_paths) - len(paths)


# ---------------------------------------------------------------------------
# residue numbering  (same contract as residue_ligand_contacts.py)
# ---------------------------------------------------------------------------
def resids_span(resids):
    """Compact 'first-last' description of a resid array, for log messages."""
    if len(resids) == 0:
        return "(none)"
    return f"{int(np.min(resids))}-{int(np.max(resids))}"


def resids_from_structure(path, protein_selection, n_res, resnames, old_resids):
    """Read receptor resids/segids from another structure file.

    The residue count must match and the residue names are checked, so a mismatched
    file is rejected rather than silently relabelling the data.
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
            f"the receptor has {n_res}. The two must match residue for residue; "
            f"check that both use the same --protein-selection.")

    new_resids = np.asarray(ref_res.resids)
    new_resnames = np.asarray(ref_res.resnames)
    try:
        new_segids = np.asarray(ref_res.segids)
    except Exception:
        new_segids = np.array([""] * n_res)

    n_mism = int(np.sum(np.asarray(resnames, dtype=str)
                        != np.asarray(new_resnames, dtype=str)))
    if n_mism:
        raise ValueError(
            f"--resid-from: {n_mism} of {n_res} residue names differ between the "
            f"receptor and '{path}', so the residues are not in the same order. "
            f"Refusing to relabel; use a structure that matches the receptor.")

    print(f"  resids remapped: receptor {resids_span(old_resids)} -> "
          f"file {resids_span(new_resids)}")
    return new_resids, new_segids


def _rmsd_no_fit(pos, ref_pos):
    """Plain RMSD between two coordinate sets, atom by atom, with no superposition.

    No superposition is applied and none is needed: every pose is docked into the
    same fixed receptor frame, so this is already ligand displacement relative to
    the protein.
    """
    diff = pos - ref_pos
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def analyse(receptor, lig_coords, pose_paths, cutoffs,
            protein_selection="protein", ligand_selection="all",
            rmsd_ref_pose=None, rmsd_ref_coords=None, rmsd_ref_label="",
            resid_offset=0, resid_from=None):
    """One pass over the poses. Returns a dict of results.

    `lig_coords` is (n_poses, n_lig_atoms, 3); every pose has been verified to be
    the same molecule with the same atom order. No periodic box is used.
    """
    protein = receptor.select_atoms(f"({protein_selection}) and {HEAVY_ONLY}")
    if protein.n_atoms == 0:
        raise ValueError(
            f"No receptor heavy atoms matched selection '{protein_selection}'. "
            f"Re-run with --list-resnames to see the residue names present.")

    n_poses, n_lig_atoms = lig_coords.shape[0], lig_coords.shape[1]
    print(f"Receptor heavy atoms: {protein.n_atoms}")
    print(f"Ligand   heavy atoms: {n_lig_atoms}  (identical in all {n_poses} poses)")

    # --- Map each receptor heavy atom to a contiguous residue index 0..Nres-1 ---
    protein_residues = protein.residues
    n_res = protein_residues.n_residues
    resids = protein_residues.resids
    resnames = protein_residues.resnames
    try:
        segids = protein_residues.segids
    except Exception:
        segids = np.array([""] * n_res)

    _, atom_local_resindex = np.unique(protein.resindices, return_inverse=True)
    print(f"Receptor residues (with heavy atoms): {n_res}")

    # --- Residue numbering ------------------------------------------------------
    resid_source = "receptor"
    if resid_from:
        resids, segids = resids_from_structure(resid_from, protein_selection,
                                               n_res, resnames, resids)
        resid_source = resid_from
    elif resid_offset:
        resids = np.asarray(resids) + int(resid_offset)
        resid_source = f"receptor + offset {resid_offset:+d}"
        print(f"Resid offset {resid_offset:+d} applied -> residues "
              f"{resids_span(resids)}")
    print(f"Residue numbering: {resid_source} ({resids_span(resids)})")

    cutoffs = np.asarray(cutoffs, dtype=float)
    n_cut = len(cutoffs)
    max_cutoff = float(cutoffs.max())

    # --- Ligand RMSD reference --------------------------------------------------
    if rmsd_ref_coords is not None:
        ref_pos = rmsd_ref_coords
        ref_index = -1                      # -1 encodes 'an external file'
        print(f"Ligand RMSD: reference = {rmsd_ref_label} (external file), no "
              f"fitting needed (all poses share the receptor frame).")
    else:
        ref_index = 0 if rmsd_ref_pose is None else int(rmsd_ref_pose)
        if ref_index >= n_poses:
            raise ValueError(
                f"--rmsd-ref-pose {ref_index} is out of range: there are {n_poses} "
                f"pose(s), valid indices 0-{n_poses - 1}.")
        ref_pos = lig_coords[ref_index]
        print(f"Ligand RMSD: reference = pose {ref_index} "
              f"({os.path.basename(pose_paths[ref_index])}), no fitting needed "
              f"(all poses share the receptor frame).")

    # --- Accumulators -----------------------------------------------------------
    # counts[c, r]           : number of poses in which residue r is in contact
    # per_pose_counts[c, p]  : number of residues contacted in pose p
    # min_dist[r]            : closest approach over all poses, capped at max_cutoff
    counts = np.zeros((n_cut, n_res), dtype=np.int64)
    per_pose_counts = np.zeros((n_cut, n_poses), dtype=np.int64)
    min_dist = np.full(n_res, np.inf, dtype=float)
    rmsd_values = np.zeros(n_poses, dtype=float)

    print(f"Analysing {n_poses} pose(s) at cutoffs "
          f"{', '.join(f'{c:g}' for c in cutoffs)} A (no periodic box) ...")
    for p in range(n_poses):
        pose_pos = lig_coords[p]
        rmsd_values[p] = _rmsd_no_fit(pose_pos, ref_pos)

        pairs, dists = capped_distance(
            protein.positions, pose_pos,
            max_cutoff=max_cutoff, box=None, return_distances=True,
        )

        cur_contact = np.zeros((n_cut, n_res), dtype=bool)
        if len(pairs) > 0:
            pair_resindex = atom_local_resindex[pairs[:, 0]]
            # Closest approach per residue in this pose, folded into the running
            # minimum over poses.
            np.minimum.at(min_dist, pair_resindex, dists)
            for ci, cutoff in enumerate(cutoffs):
                in_cut = dists <= cutoff
                if np.any(in_cut):
                    contacted = np.unique(pair_resindex[in_cut])
                    cur_contact[ci, contacted] = True

        counts += cur_contact
        per_pose_counts[:, p] = cur_contact.sum(axis=1)

        if (p + 1) % 100 == 0:
            print(f"  ...{p + 1} poses")

    # --- Derived metrics --------------------------------------------------------
    probabilities = counts / float(n_poses)         # (n_cut, n_res) in [0, 1]

    # Poses are an unordered ensemble, so episodes are defined per pose: every
    # contacting pose is its own episode and one episode lasts exactly one pose.
    # This keeps every number independent of the order the files were given in.
    num_events = counts.copy()
    lifetime_frames = (counts > 0).astype(float)
    weighted_lifetime_frames = np.log(num_events + 1.0) * lifetime_frames

    # There is no time axis for docking poses. The *_ps arrays exist only so the
    # file has the same keys as a trajectory run; they are all zero by construction.
    dt_ps = 0.0
    lifetime_ps = np.zeros_like(lifetime_frames)
    weighted_lifetime_ps = np.zeros_like(weighted_lifetime_frames)

    rmsd_mean = float(rmsd_values.mean())
    rmsd_std = float(rmsd_values.std())
    rmsd_min = float(rmsd_values.min())
    rmsd_max = float(rmsd_values.max())

    n_ever = int(np.sum(counts[-1] > 0))
    print(f"Done. {n_poses} pose(s) analysed. "
          f"{n_ever} residue(s) contacted in at least one pose at "
          f"{max_cutoff:g} A.")
    print(f"Ligand RMSD vs "
          f"{rmsd_ref_label if ref_index < 0 else f'pose {ref_index}'}: "
          f"mean = {rmsd_mean:.3f} A   sd = {rmsd_std:.3f} A   "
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
        "n_frames": n_poses,
        "dt_ps": dt_ps,
        "n_protein_atoms": protein.n_atoms,
        "n_ligand_atoms": n_lig_atoms,
        # --- ligand RMSD (per pose) ---
        "ligand_rmsd": rmsd_values,
        "ligand_rmsd_mean": rmsd_mean,
        "ligand_rmsd_std": rmsd_std,
        "ligand_rmsd_min": rmsd_min,
        "ligand_rmsd_max": rmsd_max,
        "rmsd_ref_frame": ref_index,
        "rmsd_ref_label": rmsd_ref_label if ref_index < 0
                          else os.path.basename(pose_paths[ref_index]),
        "frame_indices": np.arange(n_poses, dtype=np.int64),
        "times_ps": np.zeros(n_poses, dtype=float),
        # Docking has no trajectory to fit: every pose is already in the receptor
        # frame. Recorded with the trajectory script's key names so the two kinds of
        # file can be read by the same code.
        "protein_aligned_input": True,
        "fitted_by_script": False,
        "align_selection": "",
        "n_align_atoms": 0,
        "resid_source": resid_source,
        "resid_offset": int(resid_offset),
        # --- docking-specific ---
        "min_distance": min_dist,
        "contacts_per_pose": per_pose_counts,
        "n_poses": n_poses,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
# Description of every array written to the .npz. Used to build the structure text
# file, so that file cannot drift from what is saved. A NEW ARRAY MUST BE ADDED TO
# BOTH THIS TABLE AND save_npz, IN THE SAME ORDER.
ARRAY_DOC = [
    ("probabilities", "(n_cutoffs, n_res)", "float64",
     "Contact probability: fraction of POSES in which the residue was in contact. "
     "In [0, 1]. Equals contact_frames / n_frames. This is the main result of a "
     "docking run -- how consistently the pose ensemble puts the ligand next to "
     "this residue."),
    ("contact_frames", "(n_cutoffs, n_res)", "int64",
     "Raw number of poses in which the residue was in contact. Named 'frames' for "
     "compatibility with the trajectory script; here one frame = one pose."),
    ("num_events", "(n_cutoffs, n_res)", "int64",
     "Number of appearances = number of contacting poses, identical to "
     "contact_frames. Poses are an unordered ensemble, so each contacting pose "
     "counts as its own episode; nothing is inferred across consecutive files and "
     "no result depends on the input order."),
    ("lifetime_frames", "(n_cutoffs, n_res)", "float64",
     "1.0 where the residue is contacted in at least one pose, 0.0 otherwise: one "
     "episode lasts exactly one pose. This is NOT a kinetic lifetime -- docking "
     "poses carry no time information. Present so the file has the same keys as a "
     "trajectory run."),
    ("lifetime_ps", "(n_cutoffs, n_res)", "float64",
     "All zero. There is no time axis for docking poses (dt_ps = 0), so no "
     "picosecond conversion exists. Use lifetime_frames, or better, probabilities."),
    ("weighted_lifetime_frames", "(n_cutoffs, n_res)", "float64",
     "log(num_events + 1) * lifetime_frames = log(number of contacting poses + 1) "
     "for contacted residues, 0 otherwise. A compressed count of how many poses "
     "contact the residue: it grows with pose support but sub-linearly, so a "
     "residue contacted in 200 poses does not outweigh one contacted in 20 by a "
     "factor of ten."),
    ("weighted_lifetime_ps", "(n_cutoffs, n_res)", "float64",
     "All zero, for the same reason as lifetime_ps."),
    ("min_distance", "(n_res,)", "float64",
     "Closest approach in Angstrom: the smallest receptor-heavy-atom to "
     "ligand-heavy-atom distance seen for this residue in ANY pose. Capped at the "
     "largest cutoff -- residues never within that distance are inf, so mask with "
     "np.isfinite() before plotting. Docking-specific; the trajectory script does "
     "not write this."),
    ("contacts_per_pose", "(n_cutoffs, n_poses)", "int64",
     "Number of residues contacted in each pose, per cutoff. A pose with an "
     "unusually low count is sitting away from the pocket, which is worth knowing "
     "before averaging. Column p corresponds to pose_files[p]. Docking-specific."),
    ("ligand_rmsd", "(n_frames,)", "float64",
     "Ligand RMSD in Angstrom for each pose, over the ligand heavy atoms, measured "
     "atom by atom against the reference pose with NO superposition. Because every "
     "pose is docked into the same fixed receptor, this is ligand displacement "
     "relative to the protein: it mixes translation, rotation and conformational "
     "change, and it is a spread of the pose ensemble, not a stability. Element i "
     "corresponds to pose_files[i]."),
    ("ligand_rmsd_mean", "scalar", "float",
     "Mean of ligand_rmsd over all poses, in Angstrom. A small value means the "
     "poses agree with the reference; a large one means the ensemble is spread out."),
    ("ligand_rmsd_std", "scalar", "float",
     "Standard deviation of ligand_rmsd, in Angstrom."),
    ("ligand_rmsd_min", "scalar", "float", "Smallest value in ligand_rmsd (Angstrom)."),
    ("ligand_rmsd_max", "scalar", "float", "Largest value in ligand_rmsd (Angstrom)."),
    ("rmsd_ref_frame", "scalar", "int",
     "Index into pose_files of the pose used as the RMSD reference, so ligand_rmsd "
     "is exactly 0 there. -1 means an external --rmsd-ref-file was used instead; "
     "rmsd_ref_label names it."),
    ("rmsd_ref_label", "scalar", "str",
     "Basename of the file the ligand RMSD was measured against, whether that was "
     "one of the poses or an external reference."),
    ("frame_indices", "(n_frames,)", "int64",
     "Pose index 0..n_poses-1, i.e. just arange(n_poses). Present for structural "
     "compatibility with the trajectory script, where it maps analysed frames back "
     "to the original trajectory."),
    ("times_ps", "(n_frames,)", "float64",
     "All zero: poses have no time coordinate. Present for structural "
     "compatibility with the trajectory script."),
    ("pose_files", "(n_poses,)", "str",
     "Path of the ligand .pdb for each pose, in the analysed order. Row/column p of "
     "every per-pose array refers to this file. Docking-specific."),
    ("n_poses", "scalar", "int",
     "Number of docked poses analysed. Equal to n_frames."),
    ("protein_aligned_input", "scalar", "bool",
     "Always True. Docked poses are generated in the receptor's own frame, so there "
     "is no trajectory to fit and no alignment question to answer. Stored with the "
     "trajectory script's key name so downstream code needs no special case."),
    ("fitted_by_script", "scalar", "bool",
     "Always False: no superposition is ever applied, because none is needed."),
    ("align_selection", "scalar", "str", "Always empty: no fitting is done."),
    ("n_align_atoms", "scalar", "int", "Always 0: no fitting is done."),
    ("cutoffs", "(n_cutoffs,)", "float64",
     "The contact cutoffs in Angstrom, in the same order as axis 0 of every metric "
     "array above."),
    ("resids", "(n_res,)", "int",
     "Residue number of each receptor residue, in the same order as axis 1 of every "
     "metric array above. Follows resid_source."),
    ("resnames", "(n_res,)", "str",
     "Residue name of each receptor residue (e.g. ALA), aligned with resids."),
    ("segids", "(n_res,)", "str",
     "Segment/chain id of each receptor residue, aligned with resids. May be empty "
     "strings if the file carries no segid. (segid, resid) together are the key used "
     "to align residues across two runs."),
    ("resid_source", "scalar", "str",
     "Where the resids came from: 'receptor', 'receptor + offset N', or the path "
     "given to --resid-from."),
    ("resid_offset", "scalar", "int",
     "The --resid-offset value added to the receptor resids (0 if none)."),
    ("n_frames", "scalar", "int",
     "Number of poses analysed. Called n_frames so the file is readable by the same "
     "code as a trajectory run; for docking it is the pose count."),
    ("dt_ps", "scalar", "float",
     "Always 0: docking poses have no time separation. compare_contacts.py sees "
     "this and falls back to the *_frames arrays with a warning, which is correct."),
    ("n_protein_atoms", "scalar", "int", "Number of receptor heavy atoms used."),
    ("n_ligand_atoms", "scalar", "int",
     "Number of ligand heavy atoms used, identical in every pose (enforced)."),
    ("source_kind", "scalar", "str",
     "Always 'docking'. Distinguishes this file from a trajectory run at a glance, "
     "since the two share their array names."),
    ("topology", "scalar", "str",
     "Path to the receptor file this run used (provenance). Called 'topology' to "
     "match the trajectory script."),
    ("trajectory", "(n_poses,)", "str",
     "The ligand pose paths, duplicating pose_files under the trajectory script's "
     "key name (provenance)."),
    ("receptor", "scalar", "str", "Path to the receptor file (provenance)."),
    ("protein_selection", "scalar", "str",
     "The receptor selection string, before the heavy-atom filter was appended."),
    ("ligand_selection", "scalar", "str",
     "The selection applied inside each ligand file, before the heavy-atom filter."),
    ("heavy_atom_filter", "scalar", "str",
     "The heavy-atom filter appended to both selections."),
    ("ligand_identity_checked", "scalar", "bool",
     "Always True: the run would have aborted otherwise. Every pose was verified to "
     "have the same atom names, elements and residue names, in the same order."),
    ("ligand_atom_names", "(n_ligand_atoms,)", "str",
     "The shared ligand heavy-atom names, in coordinate order -- the signature every "
     "pose was checked against."),
    ("ligand_resnames", "(n_ligand_resnames,)", "str",
     "The distinct residue name(s) making up the ligand."),
    ("use_pbc", "scalar", "bool",
     "Always False: docked poses have no meaningful unit cell, so distances are "
     "plain Euclidean with no periodic wrapping."),
    ("stride", "scalar", "int", "Always 1. Every supplied pose is analysed."),
    ("start", "scalar", "int", "Always -1 ('not set'). Poses are not subsetted."),
    ("stop", "scalar", "int", "Always -1 ('not set'). Poses are not subsetted."),
]


def save_npz(path, res, args, pose_paths, ligand_signature):
    """Write every result array plus the run's provenance to one .npz."""
    atom_names = np.array([s[0] for s in ligand_signature], dtype=str)
    lig_resnames = np.array(sorted({s[2] for s in ligand_signature}), dtype=str)
    poses = np.array(pose_paths, dtype=object).astype(str)

    np.savez(
        path,
        probabilities=res["probabilities"],
        contact_frames=res["contact_frames"],
        num_events=res["num_events"],
        lifetime_frames=res["lifetime_frames"],
        lifetime_ps=res["lifetime_ps"],
        weighted_lifetime_frames=res["weighted_lifetime_frames"],
        weighted_lifetime_ps=res["weighted_lifetime_ps"],
        # --- docking-specific ---
        min_distance=res["min_distance"],
        contacts_per_pose=res["contacts_per_pose"],
        # --- ligand RMSD ---
        ligand_rmsd=res["ligand_rmsd"],
        ligand_rmsd_mean=res["ligand_rmsd_mean"],
        ligand_rmsd_std=res["ligand_rmsd_std"],
        ligand_rmsd_min=res["ligand_rmsd_min"],
        ligand_rmsd_max=res["ligand_rmsd_max"],
        rmsd_ref_frame=res["rmsd_ref_frame"],
        rmsd_ref_label=res["rmsd_ref_label"],
        frame_indices=res["frame_indices"],
        times_ps=res["times_ps"],
        pose_files=poses,
        n_poses=res["n_poses"],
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
        source_kind="docking",
        topology=args.receptor,
        trajectory=poses,
        receptor=args.receptor,
        protein_selection=args.protein_selection,
        ligand_selection=args.ligand_selection,
        heavy_atom_filter=HEAVY_ONLY,
        ligand_identity_checked=True,
        ligand_atom_names=atom_names,
        ligand_resnames=lig_resnames,
        use_pbc=USE_PBC,
        stride=1,
        start=-1,
        stop=-1,
    )


def write_structure_txt(path, npz_path, res, args, pose_paths, ligand_signature):
    """Write a human-readable description of the .npz produced by this run."""
    n_cut = len(res["cutoffs"])
    n_res = len(res["resids"])
    n_poses = res["n_poses"]
    lig_resnames = sorted({s[2] for s in ligand_signature})
    wrap = textwrap.TextWrapper(width=78, initial_indent=" " * 8,
                                subsequent_indent=" " * 8)

    lines = []
    lines.append("=" * 78)
    lines.append(f"STRUCTURE OF {os.path.basename(npz_path)}")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Produced by residue_ligand_contacts_docking.py -- residue-wise")
    lines.append("receptor-ligand contact analysis of DOCKED POSES (heavy atoms only,")
    lines.append("no periodic box). One pose plays the role of one trajectory frame.")
    lines.append("")
    lines.append("This run:")
    lines.append(f"  receptor          : {args.receptor}")
    lines.append(f"  ligand poses      : n_poses = {n_poses}")
    lines.append(f"  first pose        : {pose_paths[0]}")
    lines.append(f"  last pose         : {pose_paths[-1]}")
    lines.append(f"  receptor selection: {args.protein_selection}")
    lines.append(f"  ligand selection  : {args.ligand_selection}")
    lines.append(f"  heavy-atom filter : {HEAVY_ONLY}")
    lines.append(f"  ligand            : {res['n_ligand_atoms']} heavy atoms, "
                 f"resname(s) {', '.join(lig_resnames)}")
    lines.append(f"  identity check    : passed -- all {n_poses} pose(s) have the "
                 f"same atom names, elements and resnames in the same order")
    lines.append(f"  cutoffs (A)       : n_cutoffs = {n_cut} -> "
                 f"{', '.join(f'{c:g}' for c in res['cutoffs'])}")
    lines.append(f"  receptor residues : n_res = {n_res}")
    lines.append(f"  residue numbering : {res['resid_source']} "
                 f"(resids {resids_span(res['resids'])})")
    lines.append(f"  ligand RMSD       : reference = {res['rmsd_ref_label']}"
                 + (" (external file)" if res["rmsd_ref_frame"] < 0
                    else f" (pose {res['rmsd_ref_frame']})"))
    lines.append(f"                      mean = {res['ligand_rmsd_mean']:.3f} A, "
                 f"sd = {res['ligand_rmsd_std']:.3f} A, "
                 f"range {res['ligand_rmsd_min']:.3f}-{res['ligand_rmsd_max']:.3f} A")
    lines.append(f"  periodic box      : not used (docked poses have no unit cell)")
    lines.append(f"  time axis         : none -- dt_ps = 0, the *_ps arrays are zero")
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
    lines.append("The residues most consistently contacted, at 4 A:")
    lines.append("")
    lines.append("    order = np.argsort(prob_4A)[::-1]")
    lines.append("    for r in order[:20]:")
    lines.append("        print(d['resnames'][r], d['resids'][r], prob_4A[r])")
    lines.append("")
    lines.append("Per-pose quantities are indexed by pose, in the order of 'pose_files':")
    lines.append("")
    lines.append("    rmsd = d[\"ligand_rmsd\"]            # (n_poses,), Angstrom")
    lines.append("    npose = d[\"contacts_per_pose\"][ci]  # (n_poses,) residues contacted")
    lines.append("    files = d[\"pose_files\"]            # (n_poses,) which file is which")
    lines.append("")
    lines.append("Closest approach ignores the cutoffs and is per residue:")
    lines.append("")
    lines.append("    dmin = d[\"min_distance\"]           # (n_res,), inf where never close")
    lines.append("    near = np.isfinite(dmin)")
    lines.append("")
    lines.append("Scalars are 0-d arrays: use int(d[\"n_poses\"]) / float(d[\"dt_ps\"]).")
    lines.append("")
    lines.append("-" * 78)
    lines.append("ARRAYS")
    lines.append("-" * 78)
    for key, shape, dtype, desc in ARRAY_DOC:
        actual = shape
        if shape == "(n_cutoffs, n_res)":
            actual = f"(n_cutoffs, n_res) = ({n_cut}, {n_res})"
        elif shape == "(n_cutoffs, n_poses)":
            actual = f"(n_cutoffs, n_poses) = ({n_cut}, {n_poses})"
        elif shape == "(n_cutoffs,)":
            actual = f"(n_cutoffs,) = ({n_cut},)"
        elif shape == "(n_res,)":
            actual = f"(n_res,) = ({n_res},)"
        elif shape == "(n_frames,)":
            actual = f"(n_frames,) = ({n_poses},)   [one entry per pose]"
        elif shape == "(n_poses,)":
            actual = f"(n_poses,) = ({n_poses},)"
        elif shape == "(n_ligand_atoms,)":
            actual = f"(n_ligand_atoms,) = ({res['n_ligand_atoms']},)"
        elif shape == "(n_ligand_resnames,)":
            actual = f"(n_ligand_resnames,) = ({len(lig_resnames)},)"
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
        "A residue is 'in contact' in a given pose at a given cutoff if ANY of its "
        "heavy atoms lies within that cutoff of ANY ligand heavy atom. Distances "
        "come from MDAnalysis capped_distance with NO periodic box, because docked "
        "poses have no meaningful unit cell.",
        "Hydrogens are excluded from both the receptor and the ligand side, so all "
        "cutoffs refer to heavy-atom to heavy-atom distances.",
        "All cutoffs come from a single pass over the poses, so the arrays are "
        "strictly nested: a residue in contact at 3 A is necessarily in contact at "
        "4 A and above. Probability therefore increases monotonically with cutoff.",
        "EVERY LIGAND FILE WAS VERIFIED TO BE THE SAME MOLECULE before anything was "
        "computed: same heavy-atom count, same atom names, same elements and same "
        "residue names, in the same order. A mismatch aborts the run and cannot be "
        "overridden, because averaging contacts over poses of different molecules "
        "would give a meaningless profile and the atom-by-atom RMSD needs a common "
        "atom order.",
        "POSES ARE NOT FRAMES. A docking ensemble is unordered: the poses are "
        "independent samples, not consecutive points in time. So no result here "
        "depends on the order the files were supplied in. num_events is simply the "
        "number of contacting poses, and lifetime_frames is 1 for a contacted "
        "residue -- one episode, one pose. These are not kinetic quantities and must "
        "not be read as residence times.",
        "There is no time axis, so dt_ps is 0 and lifetime_ps / "
        "weighted_lifetime_ps are all zero. compare_contacts.py detects the zero dt "
        "and falls back to the *_frames arrays with a warning; that is the correct "
        "behaviour for this file, not an error.",
        "The contact probability is the fraction of poses, so its precision is "
        "limited by the pose count: with 20 poses the only possible values are "
        "multiples of 0.05, and a single pose gives values of only 0 or 1. It is an "
        "ensemble frequency over docking output, NOT a thermodynamic occupancy -- "
        "docking poses are not Boltzmann-weighted samples, and their number reflects "
        "how many the docking program was asked to write.",
        "The ligand RMSD is the root-mean-square deviation of the ligand HEAVY atoms "
        "from the reference pose, atom by atom, with no superposition. No "
        "superposition is needed because every pose sits in the same fixed receptor "
        "frame. It therefore measures how far this pose is from the reference pose, "
        "mixing translation, rotation and conformational change. Read it as the "
        "SPREAD of the pose ensemble, not as a stability: it says nothing about time.",
        "min_distance is the closest approach of each residue to the ligand over all "
        "poses, capped at the largest cutoff. Residues never within that distance in "
        "any pose are inf, so mask with np.isfinite() before using it.",
        "Resids come from the receptor file, which for a .pdb is normally the "
        "numbering you want. resid_source records whether --resid-from or "
        "--resid-offset changed that. Two runs can only be compared if they use the "
        "same numbering.",
        "This file has the same array names and shapes as one written by "
        "residue_ligand_contacts.py, so compare_contacts.py reads it directly. "
        "source_kind = 'docking' distinguishes the two. Comparing a docking run "
        "against a trajectory run will work mechanically, but the two probabilities "
        "mean different things (fraction of poses vs fraction of simulation time), "
        "so prefer docking-vs-docking comparisons.",
    ]:
        lines.append(wrap.fill(desc).lstrip())
        lines.append("")
    lines.append("=" * 78)

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)

    print(f"Loading receptor: {args.receptor}")
    try:
        receptor = mda.Universe(args.receptor)
    except Exception as e:
        raise ValueError(f"cannot read the receptor '{args.receptor}' ({e}).")

    if args.list_resnames:
        print("\nResidue names present in the receptor:")
        for name in sorted(set(receptor.atoms.resnames)):
            n = len(receptor.select_atoms(f"resname {name}").residues)
            print(f"  {name:<8} ({n} residue{'s' if n != 1 else ''})")
        return 0

    pose_paths = expand_ligand_paths(args.ligands, sort=not args.no_sort)
    print(f"Ligand poses found: {len(pose_paths)}")

    # The identity check happens here, before any contact is computed, and has no
    # override: mixed molecules would silently produce a meaningless profile.
    coords, signature, n_extra = load_poses(
        pose_paths, args.ligand_selection, extra=args.rmsd_ref_file)

    ref_coords = None
    ref_label = ""
    if args.rmsd_ref_file:
        ref_coords = coords[-1]             # the extra universe, appended last
        coords = coords[:-1]
        ref_label = os.path.basename(args.rmsd_ref_file)

    lig_resnames = sorted({s[2] for s in signature})
    print(f"  ligand identity check PASSED: {coords.shape[1]} heavy atoms, "
          f"resname(s) {', '.join(lig_resnames)}, identical in all "
          f"{coords.shape[0]} pose(s)"
          + (" and in the RMSD reference file" if args.rmsd_ref_file else "") + ".")

    if coords.shape[0] == 1:
        print("  [warn] only one pose: every contact probability can be 0 or 1 only, "
              "and the ligand RMSD is 0 by construction.")

    if args.check_only:
        print("\n--check-only: the pose set is usable. Nothing was computed or "
              "written.")
        return 0

    res = analyse(receptor, coords, pose_paths, args.cutoffs,
                  protein_selection=args.protein_selection,
                  ligand_selection=args.ligand_selection,
                  rmsd_ref_pose=args.rmsd_ref_pose,
                  rmsd_ref_coords=ref_coords,
                  rmsd_ref_label=ref_label,
                  resid_offset=args.resid_offset,
                  resid_from=args.resid_from)

    os.makedirs(args.outdir, exist_ok=True)
    npz_path = os.path.join(args.outdir, f"{args.name}.npz")
    txt_path = os.path.join(args.outdir, f"{args.name}_structure.txt")

    save_npz(npz_path, res, args, pose_paths, signature)
    print(f"Saved data      -> {npz_path}")
    write_structure_txt(txt_path, npz_path, res, args, pose_paths, signature)
    print(f"Saved structure -> {txt_path}")

    ci = int(np.argmin(np.abs(res["cutoffs"] - 4.0)))
    prob = res["probabilities"][ci]
    order = np.argsort(prob)[::-1]
    print(f"\nMost consistently contacted residues at "
          f"{res['cutoffs'][ci]:g} A (top 10 of "
          f"{int(np.sum(prob > 0))} contacted):")
    for r in order[:10]:
        if prob[r] <= 0:
            break
        seg = f"{res['segids'][r]}:" if str(res["segids"][r]) else ""
        print(f"  {seg}{res['resnames'][r]}{res['resids'][r]:<6} "
              f"{prob[r]:.3f}  ({int(res['contact_frames'][ci][r])}/"
              f"{res['n_poses']} poses, closest {res['min_distance'][r]:.2f} A)")

    print(f"\nMean ligand RMSD = {res['ligand_rmsd_mean']:.3f} A "
          f"(sd {res['ligand_rmsd_std']:.3f}, reference {res['rmsd_ref_label']}, "
          f"{res['n_poses']} poses)")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except LigandMismatch as err:
        # The check the user asked for: refuse to run on a mixed set of ligands.
        print(f"\nERROR: {err}", file=sys.stderr)
        sys.exit(3)
    except ValueError as err:
        # Selection / numbering / file problems: actionable, so report them plainly
        # rather than with a traceback.
        print(f"\nERROR: {err}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
