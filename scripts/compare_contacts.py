#!/usr/bin/env python
"""
Compare two contact_analysis.npz files and quantify how DIFFERENT the two
protein-ligand contact profiles are.

Use case: the SAME protein pocket with TWO DIFFERENT ligands. We want to know
whether the two ligands engage the pocket residues in a similar way, judged by
per-residue contact probability, contact lifetime, and weighted lifetime.

Before anything is compared, the two files are checked for a COMPATIBLE
STRUCTURE:

  1. each file must contain the expected arrays, with shapes that agree with its
     own n_cutoffs / n_res (a malformed or truncated file is rejected outright);
  2. the residue sets must match -- same number of residues, same (segid, resid)
     keys. A mismatch is an error unless --allow-residue-subset is given, in which
     case the comparison falls back to the residues common to both;
  3. the cutoff lists must match. If they differ (e.g. one file has 3, 4, 5 A and
     the other has 4, 5, 6 A) the comparison can proceed on the COMMON cutoffs
     only -- controlled by --on-cutoff-mismatch {ask,common,error}, default ask.
     No common cutoff at all is always a fatal error.

Residues are aligned by (segid, resid) so only residues present in BOTH systems
are compared; residues unique to one system are reported and excluded from the
similarity math. For each metric and each cutoff we report several complementary
measures:

  - cosine similarity  : profile shape + magnitude; 1 = identical direction.
  - cosine distance    : 1 - cosine. 0 = identical, larger = more different.
  - Pearson r          : linear correlation of per-residue values.
  - RMSD               : root-mean-square per-residue difference (lower = closer).
  - contact Jaccard    : (probability only) overlap of the *contacted residue
                         sets*, using a probability threshold. 1 = same residues
                         are contacted; ignores how strongly.

By default, residues that are zero in BOTH systems are excluded from every
measure, so "no contact vs no contact" is not counted as agreement. A residue is
kept if it is in contact in system A OR in system B. n_used reports how many
residues actually enter each score.

The headline number is a single DIFFERENCE SCORE derived from the fused index,
which combines all three metrics per residue (see below), converted from
similarity to distance.

CUTOFF WEIGHTING. The fused index is one cosine per cutoff, combined into a single
number. Those cutoffs are NOT equally informative: 3-4 A is where hydrogen bonds
and van der Waals contact live, while 8 A only says "in the neighbourhood" and can
be satisfied with a water layer in between. The cutoffs are also nested (contact at
3 A implies contact at 8 A), so the permissive cutoffs partly re-measure the strict
ones while adding loosely associated residues, which inflates agreement. The
combination is therefore a WEIGHTED mean over cutoffs, with weights w ~ 1/r by
default (--cutoff-weight inverse); 'uniform' restores the old equal treatment and
'inverse-square' (w ~ 1/r^2) concentrates the score further on close contact. The
weights are normalised over the cutoffs actually compared and are recorded in the
report, the CSV and the .npz. The uniform-weighted score is always reported next to
the weighted one, so the effect of the choice is visible.

The contact .npz files also carry a per-frame LIGAND RMSD and its average, computed
by residue_ligand_contacts.py. That is not part of the difference score -- contacts
and RMSD measure different things -- but the average for each system is reported at
the top of the summary, with the reference frame and whether the analysis script had
to fit the trajectory, since a ligand can hold the same contacts while being much
less stably bound. Files written before the RMSD existed are still comparable; those
lines then read 'not in file'.

Outputs (in --outdir):
    comparison_summary.txt   full report: header (incl. ligand RMSD), one section
                             per cutoff, combined score
    diff_<cutoff>A.txt       two columns: residue, contact difference (B - A)
    similarity.csv           machine-readable table of every measure
    similarity.npz           the same numbers plus per-residue differences
    scatter_<cutoff>A.png    only for the cutoffs chosen with --plot-cutoffs
    diff_<cutoff>A.png       only for the cutoffs chosen with --plot-cutoffs

Plots only ever show residues that are in contact in at least one system; the
non-contacted bulk of the protein is never plotted.

RESIDUE NUMBERING. Every residue label here is RESNAME+RESID taken from the .npz,
i.e. the numbering of the topology that produced it -- never a 1..N plot index. If
the labels look as though they start at 1, that is because a GROMACS .tpr
renumbers residues from 1 across the whole system, so the numbering of the original
PDB was already lost before this script saw the data. The proper fix is at the
source: re-run residue_ligand_contacts.py with --resid-from original.pdb (or
--resid-offset N). To relabel existing .npz files without re-reading the
trajectory, use --resid-offset N here; it shifts both systems equally, so residue
alignment is unaffected.

Requirements:
    pip install numpy matplotlib      (matplotlib only needed if you plot)

Usage:
    python compare_contacts.py                      # prompts for the two files
    python compare_contacts.py -a A.npz -b B.npz
    python compare_contacts.py -a A.npz -b B.npz \
        --label-a "Ligand X" --label-b "Ligand Y" --plot-cutoffs 4 5 --top 15
    python compare_contacts.py -a A.npz -b B.npz --plot-cutoffs all
    python compare_contacts.py -a A.npz -b B.npz --plot-cutoffs none

    # cutoff weighting of the fused index (default: inverse, w ~ 1/r)
    python compare_contacts.py -a A.npz -b B.npz --cutoff-weight uniform
    python compare_contacts.py -a A.npz -b B.npz --cutoff-weight inverse-square

    # differing cutoff lists: use the common ones without being asked
    python compare_contacts.py -a A.npz -b B.npz --on-cutoff-mismatch common
    # differing residue sets: compare on the shared residues
    python compare_contacts.py -a A.npz -b B.npz --allow-residue-subset
    # report the structure check and stop
    python compare_contacts.py -a A.npz -b B.npz --check-only
    # .npz resids start at 1 (from a .tpr); shift the labels to the real numbering
    python compare_contacts.py -a A.npz -b B.npz --resid-offset 20
"""

import argparse
import os
import sys
import textwrap

import numpy as np

METRIC_KEYS = ["prob", "life", "wlife"]

# How the per-cutoff fused cosines are combined into one number. Short cutoffs
# describe real contact (H-bonds, vdW) while long ones describe proximity, and
# because the cutoffs are nested the long ones partly repeat the short ones, so
# equal treatment over-weights loose association. Each entry maps the CLI choice to
# an unnormalised weight function of the cutoff r (in A); the weights are normalised
# to sum to 1 over the cutoffs actually compared.
CUTOFF_WEIGHTS = {
    "uniform":        (lambda r: np.ones_like(r),
                       "equal weight to every cutoff"),
    "inverse":        (lambda r: 1.0 / r,
                       "w ~ 1/r, favouring close contact"),
    "inverse-square": (lambda r: 1.0 / (r * r),
                       "w ~ 1/r^2, strongly favouring close contact"),
}
DEFAULT_CUTOFF_WEIGHT = "inverse"

# Arrays every contact .npz must contain, with the shape each one must have.
# 'C' = n_cutoffs, 'R' = n_res, 'F' = n_frames. Checked per file before any
# comparison.
REQUIRED_ARRAYS = {
    "probabilities":            ("C", "R"),
    "lifetime_frames":          ("C", "R"),
    "weighted_lifetime_frames": ("C", "R"),
    "cutoffs":                  ("C",),
    "resids":                   ("R",),
    "resnames":                 ("R",),
}
# Present in current files, tolerated as absent in older ones. The ligand-RMSD and
# resid-provenance entries were added when residue_ligand_contacts.py started
# reporting the ligand RMSD, so files written before that lack them and are still
# comparable -- only the RMSD lines in the report are then blank.
OPTIONAL_ARRAYS = {
    "num_events":           ("C", "R"),
    "contact_frames":       ("C", "R"),
    "lifetime_ps":          ("C", "R"),
    "weighted_lifetime_ps": ("C", "R"),
    "segids":               ("R",),
    "ligand_rmsd":          ("F",),
    "frame_indices":        ("F",),
    "times_ps":             ("F",),
}

# Scalars carrying the ligand-RMSD summary and its alignment provenance, read when
# present. Keyed by the name used in the loaded dict -> (npz key, python type).
RMSD_FIELDS = {
    "rmsd_mean":       ("ligand_rmsd_mean", float),
    "rmsd_std":        ("ligand_rmsd_std", float),
    "rmsd_min":        ("ligand_rmsd_min", float),
    "rmsd_max":        ("ligand_rmsd_max", float),
    "rmsd_ref_frame":  ("rmsd_ref_frame", int),
    "aligned_input":   ("protein_aligned_input", bool),
    "fitted":          ("fitted_by_script", bool),
    "align_selection": ("align_selection", str),
    "n_align_atoms":   ("n_align_atoms", int),
}


class StructureError(Exception):
    """Raised when a file is malformed or the two files cannot be compared."""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Compare two contact_analysis.npz contact profiles and score "
                    "how different they are.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            If -a/-b are omitted you are prompted for the two .npz paths.

            --plot-cutoffs selects which cutoffs get figures: give one or more
            cutoff values (e.g. --plot-cutoffs 4 5), 'all', or 'none'. If the
            option is omitted you are prompted. Plots always exclude residues
            that are not in contact in either system.

            The two files must be structurally compatible (same residues, same
            cutoffs). Differing cutoff lists can be reduced to the common ones
            via --on-cutoff-mismatch; differing residue sets require
            --allow-residue-subset. Use --check-only to validate and stop.

            Residue labels use the resids stored in the .npz (the topology's
            numbering). If those start at 1 because they came from a .tpr, fix it
            at the source with residue_ligand_contacts.py --resid-from, or shift
            the labels here with --resid-offset.

            --cutoff-weight sets how the per-cutoff fused cosines are averaged
            into the headline. Default 'inverse' (w ~ 1/r) weights close contact
            above mere proximity; 'uniform' treats all cutoffs equally (the old
            behaviour); 'inverse-square' (w ~ 1/r^2) is the most selective. The
            uniform-weighted score is always reported alongside for reference.
            """),
    )
    p.add_argument("-a", "--npz-a", help="First contact_analysis.npz (system A).")
    p.add_argument("-b", "--npz-b", help="Second contact_analysis.npz (system B).")
    p.add_argument("--label-a", help="Label for system A in reports/plots "
                                     "(default: derived from the path).")
    p.add_argument("--label-b", help="Label for system B in reports/plots "
                                     "(default: derived from the path).")
    p.add_argument("--lifetime-units", choices=["ps", "frames"], default="ps",
                   help="Units for the lifetime comparison. 'ps' (default) is "
                        "dt-independent, so the two trajectories may have been "
                        "saved at different time steps; falls back to frames with "
                        "a warning if a file has no/zero dt_ps.")
    p.add_argument("--contact-threshold", type=float, default=0.5,
                   help="Contact probability above which a residue counts as "
                        "'contacted' for the Jaccard overlap (default: %(default)s).")
    p.add_argument("--on-cutoff-mismatch", choices=["ask", "common", "error"],
                   default="ask",
                   help="What to do when the two files have different cutoff lists: "
                        "'ask' (default) prompts whether to continue on the common "
                        "cutoffs, 'common' does so without asking, 'error' refuses. "
                        "Having no cutoff in common is always fatal.")
    p.add_argument("--allow-residue-subset", action="store_true",
                   help="Permit the two files to cover different residue sets, "
                        "comparing only the residues common to both. Without this a "
                        "residue mismatch is an error, since comparing different "
                        "pockets (or different truncations of one) is usually a "
                        "mistake rather than an intention.")
    p.add_argument("--check-only", action="store_true",
                   help="Validate the structure of the two files, report the result, "
                        "and exit without comparing or writing anything.")
    p.add_argument("--include-double-zero", action="store_true",
                   help="Include residues that are zero in BOTH systems. Off by "
                        "default, because scoring 'no contact vs no contact' as "
                        "agreement inflates Pearson and the fused index.")
    p.add_argument("--cutoff-weight", choices=sorted(CUTOFF_WEIGHTS),
                   default=DEFAULT_CUTOFF_WEIGHT,
                   help="Weighting used when the per-cutoff scores are averaged into "
                        "the headline indices. 'inverse' (default) uses w ~ 1/r, so a "
                        "3 A contact counts more than an 8 A proximity; 'uniform' "
                        "weights all cutoffs equally; 'inverse-square' uses w ~ 1/r^2. "
                        "Weights are normalised over the cutoffs compared and recorded "
                        "in every output; the uniform-weighted score is always "
                        "reported alongside.")
    p.add_argument("--diff-metric", choices=METRIC_KEYS, default="prob",
                   help="Metric used for the two-column diff_<cutoff>A.txt files "
                        "(default: %(default)s = contact probability).")
    p.add_argument("--sort", choices=["residue", "absdiff"], default="residue",
                   help="Row order in the two-column diff files: sequence order "
                        "(default) or largest absolute difference first.")
    p.add_argument("--resid-offset", type=int, default=0, metavar="N",
                   help="Add N to every residue number before labelling, for .npz "
                        "files whose resids came from a .tpr (which renumbers from 1) "
                        "and so lost the numbering of the original structure. Applied "
                        "to both systems, after alignment, so it only changes the "
                        "labels. Prefer fixing this at the source with "
                        "residue_ligand_contacts.py --resid-from.")
    p.add_argument("--plot-cutoffs", nargs="+", metavar="A",
                   help="Cutoffs to plot: values, 'all', or 'none'. Prompted if omitted.")
    p.add_argument("--top", type=int, default=10,
                   help="How many most-divergent residues to list per cutoff in the "
                        "summary (default: %(default)s).")
    p.add_argument("-o", "--outdir", default="comparison_output",
                   help="Output directory (default: %(default)s).")
    p.add_argument("--cmap", default="viridis", help="Colormap for the heatmap.")
    p.add_argument("--no-heatmap", action="store_true",
                   help="Skip the across-cutoff similarity heatmap.")

    args = p.parse_args(argv)
    if args.top < 0:
        p.error("--top must be >= 0")
    return args


def ask_path(prompt):
    """Prompt for an existing file path."""
    while True:
        try:
            ans = input(prompt).strip().strip('"').strip("'")
        except EOFError:
            raise SystemExit("\nNo input available; pass the files with -a and -b.")
        if not ans:
            print("  Please enter a path (or Ctrl-C to quit).")
        elif not os.path.isfile(ans):
            print(f"  Not a file: {ans}")
        else:
            return ans


def default_label(path, fallback):
    """Derive a readable label from a path like <system>/contacts_output/x.npz."""
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    grand = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
    for cand in (grand, parent, os.path.splitext(os.path.basename(path))[0]):
        if cand and cand not in ("contacts_output", ".", os.sep):
            return cand
    return fallback


def resolve_plot_cutoffs(tokens, cutoffs):
    """Turn --plot-cutoffs tokens into a list of cutoff indices."""
    if tokens is None:
        return None
    low = [str(t).strip().lower() for t in tokens]
    if "none" in low:
        return []
    if "all" in low:
        return list(range(len(cutoffs)))
    idx = []
    for t in low:
        try:
            val = float(t)
        except ValueError:
            raise SystemExit(f"--plot-cutoffs: '{t}' is not a number, 'all' or 'none'.")
        hit = np.where(np.isclose(cutoffs, val))[0]
        if len(hit) == 0:
            raise SystemExit(f"--plot-cutoffs: cutoff {val:g} A is not in this data "
                             f"(available: {', '.join(f'{c:g}' for c in cutoffs)}).")
        idx.append(int(hit[0]))
    return sorted(set(idx))


def prompt_plot_cutoffs(cutoffs):
    """Interactively ask which cutoffs to plot."""
    avail = ", ".join(f"{c:g}" for c in cutoffs)
    print(f"\nCutoffs available for plotting (A): {avail}")
    while True:
        try:
            ans = input("Which cutoff(s) to plot? [values / all / none, "
                        "default none]: ").strip()
        except EOFError:
            return []
        if not ans:
            return []
        try:
            return resolve_plot_cutoffs(ans.replace(",", " ").split(), cutoffs)
        except SystemExit as e:
            print(f"  {e}")


# ---------------------------------------------------------------------------
# structure validation
# ---------------------------------------------------------------------------
def validate_file(d, npz_path):
    """Check one loaded .npz is internally consistent. Returns (n_cut, n_res).

    Verifies that the required arrays exist and that every array's shape agrees
    with the file's own n_cutoffs and n_res, so a truncated or hand-edited file is
    rejected here rather than producing nonsense downstream.
    """
    missing = [k for k in REQUIRED_ARRAYS if k not in d.files]
    if missing:
        raise StructureError(
            f"{npz_path}: not a contact analysis file -- missing array(s): "
            f"{', '.join(missing)}.\n"
            f"  Arrays present: {', '.join(d.files) if d.files else '(none)'}\n"
            f"  Expected a .npz written by residue_ligand_contacts.py.")

    # The two dimensions are defined by the 1-D metadata arrays.
    cutoffs = np.atleast_1d(np.asarray(d["cutoffs"], dtype=float))
    n_cut, n_res = len(cutoffs), len(np.atleast_1d(d["resids"]))
    if n_cut == 0:
        raise StructureError(f"{npz_path}: 'cutoffs' is empty; nothing to compare.")
    if n_res == 0:
        raise StructureError(f"{npz_path}: 'resids' is empty; no residues to compare.")

    # n_frames sizes the per-frame arrays (the ligand RMSD series). It is stored as a
    # scalar; fall back to the length of ligand_rmsd itself for files that somehow
    # carry one without the other, and skip those checks entirely if neither exists.
    if "n_frames" in d.files:
        n_frames = int(d["n_frames"])
    elif "ligand_rmsd" in d.files:
        n_frames = len(np.atleast_1d(d["ligand_rmsd"]))
    else:
        n_frames = None

    dims = {"C": n_cut, "R": n_res, "F": n_frames}
    problems = []
    for key, spec in list(REQUIRED_ARRAYS.items()) + list(OPTIONAL_ARRAYS.items()):
        if key not in d.files:
            continue
        if any(dims[s] is None for s in spec):
            continue                    # dimension unknown -> nothing to check against
        want = tuple(dims[s] for s in spec)
        got = tuple(np.atleast_1d(d[key]).shape)
        if got != want:
            problems.append(f"    {key}: expected {want}, found {got}")
    if problems:
        raise StructureError(
            f"{npz_path}: inconsistent array shapes for n_cutoffs={n_cut}, "
            f"n_res={n_res}:\n" + "\n".join(problems) +
            "\n  The file looks truncated or edited; re-run the analysis.")

    # Duplicated cutoffs would make 'compare on common cutoffs' ambiguous.
    if len(np.unique(cutoffs)) != n_cut:
        raise StructureError(f"{npz_path}: 'cutoffs' contains duplicate values "
                             f"({', '.join(f'{c:g}' for c in cutoffs)}).")
    if np.any(cutoffs <= 0) or not np.all(np.isfinite(cutoffs)):
        raise StructureError(f"{npz_path}: 'cutoffs' must all be finite and > 0 "
                             f"(found {', '.join(f'{c:g}' for c in cutoffs)}).")
    return n_cut, n_res


def reconcile_cutoffs(A, B, mode, label_a, label_b):
    """Decide which cutoffs to compare on. Returns (cutoffs, idx_A, idx_B, note).

    Identical lists are used as-is. Differing lists fall back to the intersection,
    subject to `mode`: 'error' refuses, 'common' proceeds silently, 'ask' prompts.
    """
    ca, cb = A["cutoffs"], B["cutoffs"]
    if np.array_equal(ca, cb):
        return ca, np.arange(len(ca)), np.arange(len(cb)), None

    # np.intersect1d also sorts, which is what we want for the report.
    common = np.intersect1d(ca, cb)
    only_a = np.setdiff1d(ca, cb)
    only_b = np.setdiff1d(cb, ca)

    def fmt_list(v):
        return ", ".join(f"{x:g}" for x in v) if len(v) else "(none)"

    detail = (f"  {label_a}: {fmt_list(ca)}\n"
              f"  {label_b}: {fmt_list(cb)}\n"
              f"  only in {label_a}: {fmt_list(only_a)}\n"
              f"  only in {label_b}: {fmt_list(only_b)}\n"
              f"  in common:        {fmt_list(common)}")

    if len(common) == 0:
        raise StructureError("The two files share no cutoff, so there is nothing "
                             f"to compare:\n{detail}")
    if mode == "error":
        raise StructureError(
            f"Cutoff lists differ:\n{detail}\n"
            f"  Re-run with --on-cutoff-mismatch common to compare on the "
            f"{len(common)} shared cutoff(s), or regenerate the files with "
            f"matching --cutoffs.")

    print(f"\n[!] The two files have different cutoff lists (A):\n{detail}")
    if mode == "ask":
        try:
            ans = input(f"    Compare using the {len(common)} common cutoff(s) "
                        f"[{fmt_list(common)}]? [y/N]: ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            raise StructureError("Aborted: cutoff lists differ and the common-cutoff "
                                 "comparison was declined.")
    print(f"    -> comparing on common cutoffs: {fmt_list(common)}")

    idx_A = np.array([int(np.where(ca == c)[0][0]) for c in common], dtype=int)
    idx_B = np.array([int(np.where(cb == c)[0][0]) for c in common], dtype=int)
    note = (f"cutoff lists differed; compared on the {len(common)} common cutoff(s). "
            f"Dropped: {label_a} {fmt_list(only_a)}; {label_b} {fmt_list(only_b)}.")
    return common, idx_A, idx_B, note


def check_residue_sets(A, B, label_a, label_b, allow_subset):
    """Verify the two files describe the same residues; returns a note or None.

    Comparing two different pockets (or two different truncations of one) is
    almost always a mistake, so a mismatch is fatal unless explicitly allowed.
    """
    n_a, n_b = len(A["resids"]), len(B["resids"])
    key_A = {(str(s), int(r)) for s, r in zip(A["segids"], A["resids"])}
    key_B = {(str(s), int(r)) for s, r in zip(B["segids"], B["resids"])}
    shared = key_A & key_B
    if n_a == n_b and key_A == key_B:
        return None

    only_a, only_b = sorted(key_A - key_B), sorted(key_B - key_A)

    def fmt_keys(keys, n=10):
        head = ", ".join(f"{s}{r}" if s.strip() else str(r) for s, r in keys[:n])
        return head + (" ..." if len(keys) > n else "")

    detail = (f"  {label_a}: {n_a} residues\n"
              f"  {label_b}: {n_b} residues\n"
              f"  shared: {len(shared)}\n"
              f"  only in {label_a} ({len(only_a)}): {fmt_keys(only_a)}\n"
              f"  only in {label_b} ({len(only_b)}): {fmt_keys(only_b)}")
    if not shared:
        raise StructureError("The two files share no residue, so there is nothing "
                             f"to compare:\n{detail}\n"
                             "  Are these really the same protein? Check that both "
                             "runs used the same --protein-selection and topology.")
    if not allow_subset:
        raise StructureError(
            f"The two files describe different residue sets:\n{detail}\n"
            f"  A meaningful comparison needs the same residues on both sides. "
            f"Either regenerate the files with the same --protein-selection and "
            f"topology, or re-run with --allow-residue-subset to compare on the "
            f"{len(shared)} shared residue(s).")

    print(f"\n[!] Residue sets differ; comparing on the {len(shared)} shared "
          f"residue(s):\n{detail}")
    return (f"residue sets differed ({n_a} vs {n_b}); compared on the {len(shared)} "
            f"shared residue(s).")


# ---------------------------------------------------------------------------
# loading / alignment
# ---------------------------------------------------------------------------
def load(npz_path, lifetime_units):
    """Load one contact_analysis.npz into a dict of the metrics we compare."""
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Cannot find npz file: {npz_path}")
    try:
        d = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        raise StructureError(f"{npz_path}: cannot be read as a .npz file ({e}).")

    n_cut, n_res = validate_file(d, npz_path)
    print(f"  structure OK: {n_cut} cutoffs x {n_res} residues")

    dt_ps = float(d["dt_ps"]) if "dt_ps" in d.files else 0.0
    use_ps = (lifetime_units == "ps") and (dt_ps > 0.0)

    if lifetime_units == "ps" and not use_ps:
        print(f"  [warn] {npz_path}: dt_ps missing/zero; using frame units for lifetime.")

    life = d["lifetime_ps"] if use_ps else d["lifetime_frames"]
    wlife = d["weighted_lifetime_ps"] if use_ps else d["weighted_lifetime_frames"]

    return {
        "path":     npz_path,
        "cutoffs":  np.asarray(d["cutoffs"], dtype=float),
        "resids":   np.asarray(d["resids"]),
        "resnames": np.asarray(d["resnames"]),
        "segids":   np.asarray(d["segids"]) if "segids" in d.files
                    else np.array([""] * len(d["resids"])),
        "prob":     np.asarray(d["probabilities"], dtype=float),   # (n_cut, n_res)
        "life":     np.asarray(life, dtype=float),
        "wlife":    np.asarray(wlife, dtype=float),
        "used_ps":  use_ps,
        "n_frames": int(d["n_frames"]) if "n_frames" in d.files else -1,
        "dt_ps":    dt_ps,
        # Where the resids came from. Absent in files written before
        # residue_ligand_contacts.py recorded it, hence the empty default.
        "resid_source": (str(d["resid_source"]) if "resid_source" in d.files else ""),
        # The per-frame ligand RMSD series, when the file carries it.
        "ligand_rmsd": (np.asarray(d["ligand_rmsd"], dtype=float)
                        if "ligand_rmsd" in d.files else None),
        **read_rmsd_summary(d),
    }


def read_rmsd_summary(d):
    """Pull the ligand-RMSD summary scalars out of a loaded .npz.

    Returns a dict with one entry per RMSD_FIELDS key, and has_rmsd telling whether
    the file carries an RMSD at all. Files written before residue_ligand_contacts.py
    computed the ligand RMSD have none of these, so every value is a NaN/empty
    placeholder and the reports say 'not in file' rather than inventing a number.
    """
    out = {"has_rmsd": "ligand_rmsd_mean" in d.files}
    for name, (key, cast) in RMSD_FIELDS.items():
        if key in d.files:
            try:
                out[name] = cast(d[key])
            except Exception:
                out[name] = cast() if cast is not float else float("nan")
        else:
            out[name] = {float: float("nan"), int: -1,
                         bool: False, str: ""}[cast]
    return out


def align_residues(A, B):
    """Return index arrays selecting the residues common to both, by (segid, resid).

    Also returns the aligned metadata and lists of residues unique to each side.
    """
    key_A = list(zip([str(s) for s in A["segids"]], [int(r) for r in A["resids"]]))
    key_B = list(zip([str(s) for s in B["segids"]], [int(r) for r in B["resids"]]))

    # Duplicate (segid, resid) keys would silently collapse in the maps below and
    # mis-pair residues. This happens with topologies that carry no chain info
    # (e.g. .gro) when a multi-chain protein restarts resids per chain.
    for label, keys in ((A["path"], key_A), (B["path"], key_B)):
        if len(set(keys)) != len(keys):
            dup = sorted({k for k in keys if keys.count(k) > 1})
            raise StructureError(
                f"{label}: (segid, resid) is not unique -- {len(dup)} duplicated "
                f"key(s), e.g. {dup[:5]}. Residues cannot be aligned unambiguously. "
                f"Re-run the analysis with a topology that carries chain/segid "
                f"information (.tpr or .pdb rather than .gro).")

    map_A = {k: i for i, k in enumerate(key_A)}
    map_B = {k: i for i, k in enumerate(key_B)}

    common = [k for k in key_A if k in map_B]     # preserve A's order
    only_A = [k for k in key_A if k not in map_B]
    only_B = [k for k in key_B if k not in map_A]

    idx_A = np.array([map_A[k] for k in common], dtype=int)
    idx_B = np.array([map_B[k] for k in common], dtype=int)

    resids = A["resids"][idx_A]
    resnames = A["resnames"][idx_A]
    segids = A["segids"][idx_A]

    # Sanity check: resname mismatch at the same (segid, resid) is unexpected for
    # the same protein and worth flagging.
    mism = [(segids[i], resids[i], resnames[i], B["resnames"][idx_B][i])
            for i in range(len(common))
            if str(resnames[i]) != str(B["resnames"][idx_B][i])]

    return idx_A, idx_B, resids, resnames, segids, only_A, only_B, mism


def resid_source_note(A, B, offset):
    """One line describing where the residue numbers came from.

    Recorded in the reports because a .tpr renumbers residues from 1, so identical
    labels in two runs do not by themselves prove the numbering is the original one.
    """
    sa, sb = A.get("resid_source", ""), B.get("resid_source", "")
    if sa and sb:
        src = sa if sa == sb else f"A: {sa}; B: {sb}"
    else:
        src = "not recorded (file predates resid_source)"
    if offset:
        src += f", plus --resid-offset {offset:+d} applied here"
    return src


def residue_labels(resnames, resids, segids):
    """RESNAME+RESID labels, prefixed with the segid when the topology has one."""
    has_seg = any(str(s).strip() for s in segids)
    if has_seg:
        return np.array([f"{str(s).strip()}:{n}{r}"
                         for s, n, r in zip(segids, resnames, resids)])
    return np.array([f"{n}{r}" for n, r in zip(resnames, resids)])


# ------------------------------ similarity measures ------------------------
def cosine_similarity(a, b):
    if len(a) == 0:
        return np.nan
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 and nb == 0:
        return 1.0                      # both all-zero -> identical
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pearson(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmsd(a, b):
    if len(a) == 0:
        return np.nan
    return float(np.sqrt(np.mean((a - b) ** 2)))


def jaccard(a, b, threshold):
    sa, sb = a >= threshold, b >= threshold
    union = np.sum(sa | sb)
    if union == 0:
        return 1.0                      # neither ligand contacts anything -> trivially equal
    return float(np.sum(sa & sb) / union)


def cosine_distance(cos):
    """1 - cosine similarity. 0 = identical profiles, larger = more different."""
    return np.nan if np.isnan(cos) else float(1.0 - cos)


def angular_distance(cos):
    """arccos(cosine)/pi in [0, 1]. A true metric, unlike 1 - cosine."""
    if np.isnan(cos):
        return np.nan
    return float(np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi)


def keep_mask(a, b):
    """Boolean mask of positions where a OR b is non-zero (i.e. drop both-zero).

    Used to exclude residues that neither ligand contacts, so "0 vs 0" is not
    scored as agreement. Small tolerance guards against tiny float noise.
    """
    return (np.abs(a) > 1e-12) | (np.abs(b) > 1e-12)


def zscore_pair(a, b):
    """Z-score two vectors of the SAME metric using their POOLED mean/std.

    Pooling across both systems puts them on one common scale, so a metric with
    a large numeric range (e.g. weighted lifetime) does not dominate the fused
    vector over probability (0-1). Returns (za, zb); all-zeros if std is 0.
    """
    if len(a) == 0:
        return a.astype(float), b.astype(float)
    pooled = np.concatenate([a, b])
    mu = pooled.mean()
    sd = pooled.std()
    if sd == 0:
        return np.zeros_like(a, dtype=float), np.zeros_like(b, dtype=float)
    return (a - mu) / sd, (b - mu) / sd


def cutoff_weights(cutoffs, scheme):
    """Normalised weight per cutoff for combining the per-cutoff scores.

    Short cutoffs describe actual contact while long ones describe proximity, and the
    cutoffs are nested (a 3 A contact is also a 8 A contact), so equal weighting lets
    loose association dominate. The weights come from CUTOFF_WEIGHTS and are
    normalised to sum to 1 over the cutoffs ACTUALLY compared -- so the scheme means
    the same thing whether six cutoffs survived reconciliation or two.
    """
    if scheme not in CUTOFF_WEIGHTS:
        raise StructureError(f"Unknown cutoff weighting scheme: {scheme!r}")
    r = np.asarray(cutoffs, dtype=float)
    w = np.asarray(CUTOFF_WEIGHTS[scheme][0](r), dtype=float)
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise StructureError(
            f"Cutoff weighting '{scheme}' produced no usable weights for cutoffs "
            f"{', '.join(f'{c:g}' for c in r)}.")
    return w / total


def weighted_nanmean(values, weights):
    """Weighted mean of `values`, ignoring NaN entries and renormalising the weights.

    A cutoff whose score is NaN (e.g. no residue in contact there) is dropped rather
    than poisoning the average, and the remaining weights are rescaled to sum to 1 so
    the result stays on the same scale as the individual scores.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(ok):
        return np.nan
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))


def interpret_distance(d):
    if np.isnan(d):    return "not enough data to judge"
    if d <= 0.10:      return "near-identical interaction profiles"
    if d <= 0.25:      return "broadly similar, minor differences"
    if d <= 0.50:      return "partially similar, clear differences"
    if d <= 0.75:      return "substantially different interaction profiles"
    return "essentially unrelated interaction profiles"


# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)

    npz_a = args.npz_a or ask_path("Path to the FIRST contact .npz  (system A): ")
    npz_b = args.npz_b or ask_path("Path to the SECOND contact .npz (system B): ")
    label_a = args.label_a or default_label(npz_a, "Ligand A")
    label_b = args.label_b or default_label(npz_b, "Ligand B")
    if label_a == label_b:
        label_a, label_b = f"{label_a} (A)", f"{label_b} (B)"
    ignore_dz = not args.include_double_zero

    print(f"Loading {label_a}: {npz_a}")
    A = load(npz_a, args.lifetime_units)
    print(f"Loading {label_b}: {npz_b}")
    B = load(npz_b, args.lifetime_units)

    # --- Structure compatibility, before any comparison ----------------------
    print("\nChecking that the two files can be compared ...")
    cutoffs, cut_A, cut_B, cutoff_note = reconcile_cutoffs(
        A, B, args.on_cutoff_mismatch, label_a, label_b)
    residue_note = check_residue_sets(A, B, label_a, label_b,
                                      args.allow_residue_subset)

    # Restrict every metric array to the compared cutoffs, so all downstream code
    # can assume axis 0 follows `cutoffs`.
    for S, ci in ((A, cut_A), (B, cut_B)):
        for key in METRIC_KEYS:
            S[key] = S[key][ci]
        S["cutoffs"] = S["cutoffs"][ci]

    life_unit = "ps" if (A["used_ps"] and B["used_ps"]) else "frames"

    (idx_A, idx_B, resids, resnames, segids,
     only_A, only_B, mism) = align_residues(A, B)
    n_common = len(resids)
    if n_common == 0:
        raise StructureError("No residues in common; cannot compare.")

    # Residue numbers come from the .npz, i.e. from the topology of each run. The
    # offset is applied AFTER alignment (which used the stored resids), so it only
    # affects the labels that reach the reports and plots.
    if args.resid_offset:
        resids = np.asarray(resids) + args.resid_offset
        print(f"  resid offset     : {args.resid_offset:+d} applied to the labels "
              f"-> residues {int(np.min(resids))}-{int(np.max(resids))}")
    labels = residue_labels(resnames, resids, segids)

    print(f"  cutoffs compared : {', '.join(f'{c:g}' for c in cutoffs)}")
    print(f"  cutoff weighting : {args.cutoff_weight} "
          f"({CUTOFF_WEIGHTS[args.cutoff_weight][1]})")
    print(f"  residues compared: {n_common}")
    print(f"  residue numbering: {resid_source_note(A, B, args.resid_offset)}")
    for label, S in ((label_a, A), (label_b, B)):
        if S["has_rmsd"]:
            print(f"  ligand RMSD ({label}): mean {S['rmsd_mean']:.3f} A "
                  f"(sd {S['rmsd_std']:.3f}, ref frame {S['rmsd_ref_frame']}, "
                  f"{'fitted by script' if S['fitted'] else 'no fitting'})")
        else:
            print(f"  ligand RMSD ({label}): not in file (predates the RMSD feature)")
    if mism:
        print(f"  [warn] {len(mism)} residue-name mismatches at shared (segid,resid), e.g. "
              f"{mism[0][0]}{mism[0][1]}: {label_a}={mism[0][2]} vs {label_b}={mism[0][3]}")
    if not cutoff_note and not residue_note and not mism:
        print("  the two files are fully compatible.")

    if args.check_only:
        print("\n--check-only: structure verified, exiting without comparing.")
        return 0

    metrics = [
        ("prob",  "contact probability", A["prob"],  B["prob"]),
        ("life",  f"contact lifetime ({life_unit})", A["life"],  B["life"]),
        ("wlife", "weighted lifetime",   A["wlife"], B["wlife"]),
    ]

    # --- Per-residue values and differences, per metric per cutoff -----------
    # vals_A/vals_B/diffs are (n_metrics, n_cut, n_common); keep is (n_cut, n_common).
    n_cut = len(cutoffs)
    vals_A = np.array([[m[2][ci, idx_A] for ci in range(n_cut)] for m in metrics])
    vals_B = np.array([[m[3][ci, idx_B] for ci in range(n_cut)] for m in metrics])
    diffs = vals_B - vals_A

    # One mask per cutoff: residue in contact in A or B. Lifetime and weighted
    # lifetime are zero exactly where probability is zero (a residue in contact for
    # >=1 frame always has >=1 episode), so the probability mask is the correct
    # "non-zero in at least one system" filter for all three metrics.
    if ignore_dz:
        keep = np.array([keep_mask(vals_A[0, ci], vals_B[0, ci]) for ci in range(n_cut)])
    else:
        keep = np.ones((n_cut, n_common), dtype=bool)

    # --- Similarity table: rows = (metric, cutoff) --------------------------
    rows = []
    cos_by_metric = {k: [] for k in METRIC_KEYS}
    for mi, (mkey, mlabel, _, _) in enumerate(metrics):
        for ci, cutoff in enumerate(cutoffs):
            a_full, b_full = vals_A[mi, ci], vals_B[mi, ci]
            # Jaccard uses the full set (both-zero residues are below threshold in
            # both, so they never enter the union -> masking would not change it).
            jac = (jaccard(a_full, b_full, args.contact_threshold)
                   if mkey == "prob" else np.nan)
            a, b = a_full[keep[ci]], b_full[keep[ci]]
            cos = cosine_similarity(a, b)
            rows.append({
                "metric": mkey, "metric_label": mlabel, "cutoff": float(cutoff),
                "cosine": cos, "distance": cosine_distance(cos),
                "angular": angular_distance(cos),
                "pearson": pearson(a, b), "rmsd": rmsd(a, b),
                "jaccard": jac, "n_used": int(len(a)),
            })
            cos_by_metric[mkey].append(cos)

    # Weights for combining the per-cutoff scores. Applied to every across-cutoff
    # average below, so the per-metric indices and the fused index agree on how much
    # each cutoff counts.
    cut_w = cutoff_weights(cutoffs, args.cutoff_weight)
    cut_w_uniform = cutoff_weights(cutoffs, "uniform")

    per_metric_index = {k: weighted_nanmean(cos_by_metric[k], cut_w)
                        for k in cos_by_metric}
    overall_index = float(np.nanmean(list(per_metric_index.values())))

    # --- Fused joint index (all three metrics together, per residue) ---------
    # For each cutoff we build, per residue, a fused feature vector
    #     [z(prob), z(life), z(wlife)]
    # where each metric is z-scored using its pooled (A+B) mean/std so the three
    # share a common scale. Stacking over residues gives one long vector per
    # system; their cosine similarity is a SINGLE number that reflects all three
    # metrics jointly (rather than three separate scores averaged).
    fused_cosine, fused_rmsd, fused_n = [], [], []
    for ci in range(n_cut):
        k = keep[ci]
        feats_A, feats_B = [], []
        for mi in range(len(metrics)):
            # Z-score over the KEPT residues only, so dropped co-zeros do not
            # shift the mean/std used for standardisation.
            za, zb = zscore_pair(vals_A[mi, ci][k], vals_B[mi, ci][k])
            feats_A.append(za)
            feats_B.append(zb)
        vecA = np.column_stack(feats_A).ravel() if feats_A[0].size else np.array([])
        vecB = np.column_stack(feats_B).ravel() if feats_B[0].size else np.array([])
        fused_cosine.append(cosine_similarity(vecA, vecB))
        fused_rmsd.append(rmsd(vecA, vecB))
        fused_n.append(int(np.count_nonzero(k)))

    # The per-cutoff cosines are combined with the cutoff weights, so a 3 A contact
    # counts more towards the headline than an 8 A proximity. The uniform-weighted
    # value is kept as well and reported next to it, so the effect of the weighting
    # choice is always visible rather than baked silently into one number.
    fused_index = weighted_nanmean(fused_cosine, cut_w)
    fused_index_uniform = weighted_nanmean(fused_cosine, cut_w_uniform)

    # --- The headline: similarity converted to a difference score ------------
    difference_score = cosine_distance(fused_index)
    difference_angular = angular_distance(fused_index)
    difference_score_uniform = cosine_distance(fused_index_uniform)
    overall_difference = cosine_distance(overall_index)

    os.makedirs(args.outdir, exist_ok=True)

    ctx = {
        "npz_a": npz_a, "npz_b": npz_b, "label_a": label_a, "label_b": label_b,
        "life_unit": life_unit, "ignore_dz": ignore_dz, "args": args,
        "cutoffs": cutoffs, "metrics": metrics, "rows": rows, "labels": labels,
        "resids": resids, "resnames": resnames, "segids": segids,
        "vals_A": vals_A, "vals_B": vals_B, "diffs": diffs, "keep": keep,
        "n_common": n_common, "only_A": only_A, "only_B": only_B, "mism": mism,
        "cutoff_note": cutoff_note, "residue_note": residue_note,
        "resid_source_note": resid_source_note(A, B, args.resid_offset),
        "cutoffs_a": A["cutoffs"], "cutoffs_b": B["cutoffs"],
        "per_metric_index": per_metric_index, "overall_index": overall_index,
        "fused_cosine": fused_cosine, "fused_rmsd": fused_rmsd, "fused_n": fused_n,
        "fused_index": fused_index, "difference_score": difference_score,
        "difference_angular": difference_angular,
        "overall_difference": overall_difference, "A": A, "B": B,
        "cutoff_weight_scheme": args.cutoff_weight,
        "cutoff_weight_note": CUTOFF_WEIGHTS[args.cutoff_weight][1],
        "cutoff_w": cut_w,
        "fused_index_uniform": fused_index_uniform,
        "difference_score_uniform": difference_score_uniform,
    }

    # --- Reports --------------------------------------------------------------
    summary_path = os.path.join(args.outdir, "comparison_summary.txt")
    summary = build_summary(ctx)
    with open(summary_path, "w") as fh:
        fh.write(summary)
    print("\n" + summary)
    print(f"Saved summary   -> {summary_path}")

    diff_paths = write_diff_tables(ctx)
    print(f"Saved diff table{'s' if len(diff_paths) != 1 else ''} -> "
          f"{os.path.join(args.outdir, f'diff_<cutoff>A.txt')} ({len(diff_paths)} files)")

    save_csv(ctx)
    save_npz(ctx)
    print(f"Saved data      -> {os.path.join(args.outdir, 'similarity.csv')}, "
          f"{os.path.join(args.outdir, 'similarity.npz')}")

    # --- Plots ----------------------------------------------------------------
    plot_idx = resolve_plot_cutoffs(args.plot_cutoffs, cutoffs)
    if plot_idx is None:
        plot_idx = prompt_plot_cutoffs(cutoffs)
    if plot_idx:
        make_plots(ctx, plot_idx)
    else:
        print("No plots requested (--plot-cutoffs).")

    return 0


# ---------------------------------------------------------------------------
# summary report
# ---------------------------------------------------------------------------
def build_summary(ctx):
    """Full text report: header, one section per cutoff, combined score at the end."""
    args = ctx["args"]
    cutoffs, rows, metrics = ctx["cutoffs"], ctx["rows"], ctx["metrics"]
    L = []
    bar = "=" * 78
    sub = "-" * 78

    L += [bar, "CONTACT PROFILE COMPARISON", bar, ""]
    L += [f"  System A : {ctx['label_a']}",
          f"             {ctx['npz_a']}",
          f"  System B : {ctx['label_b']}",
          f"             {ctx['npz_b']}",
          ""]
    L += [f"  frames analysed      : A = {ctx['A']['n_frames']}, B = {ctx['B']['n_frames']}",
          f"  effective dt (ps)    : A = {ctx['A']['dt_ps']:g}, B = {ctx['B']['dt_ps']:g}",
          f"  lifetime units       : {ctx['life_unit']}",
          f"  cutoffs (A)          : {', '.join(f'{c:g}' for c in cutoffs)}",
          f"  cutoff weighting     : {ctx['cutoff_weight_scheme']}  "
          f"({ctx['cutoff_weight_note']})",
          f"  contact threshold    : {args.contact_threshold:g}  (Jaccard only)",
          f"  ignore double-zero   : {ctx['ignore_dz']}",
          f"  residue numbering    : {ctx['resid_source_note']}",
          ""]

    L += rmsd_section(ctx)
    if ctx["cutoff_note"] or ctx["residue_note"]:
        L += ["  STRUCTURE NOTES:"]
        if ctx["cutoff_note"]:
            L += [textwrap.fill(ctx["cutoff_note"], width=76,
                                initial_indent="    - ", subsequent_indent="      ")]
        if ctx["residue_note"]:
            L += [textwrap.fill(ctx["residue_note"], width=76,
                                initial_indent="    - ", subsequent_indent="      ")]
        L += [""]
    L += [f"  residues in both systems : {ctx['n_common']}"]
    if ctx["only_A"]:
        L += [f"  only in {ctx['label_a']} ({len(ctx['only_A'])}, excluded): "
              + ", ".join(f"{s}{r}" for s, r in ctx["only_A"][:20])
              + (" ..." if len(ctx["only_A"]) > 20 else "")]
    if ctx["only_B"]:
        L += [f"  only in {ctx['label_b']} ({len(ctx['only_B'])}, excluded): "
              + ", ".join(f"{s}{r}" for s, r in ctx["only_B"][:20])
              + (" ..." if len(ctx["only_B"]) > 20 else "")]
    if ctx["mism"]:
        L += [f"  [warn] {len(ctx['mism'])} residue-name mismatches at shared "
              f"(segid, resid), e.g. {ctx['mism'][0][0]}{ctx['mism'][0][1]}: "
              f"{ctx['mism'][0][2]} vs {ctx['mism'][0][3]}"]
    L += ["",
          "  Only residues in contact in at least one system are scored;",
          "  n_used gives that count per cutoff. distance = 1 - cosine.",
          "  Residue labels carry the resid stored in each .npz, i.e. the numbering",
          "  of the topology used for the analysis, not a 1..N index.",
          ""]

    # ---- one section per cutoff ----
    for ci, cutoff in enumerate(cutoffs):
        L += [sub, f"CUTOFF {cutoff:g} A", sub, ""]
        L += [f"  residues scored (n_used) : {ctx['fused_n'][ci]} of {ctx['n_common']}"]
        L += [""]
        L += [f"  {'metric':<24}{'cosine':>9}{'distance':>10}{'pearson':>9}"
              f"{'rmsd':>10}{'jaccard':>9}"]
        for mkey, mlabel, _, _ in metrics:
            r = next(r for r in rows
                     if r["metric"] == mkey and r["cutoff"] == float(cutoff))
            jac = f"{r['jaccard']:.3f}" if not np.isnan(r["jaccard"]) else "-"
            L += [f"  {mlabel:<24}{fmt(r['cosine']):>9}{fmt(r['distance']):>10}"
                  f"{fmt(r['pearson']):>9}{fmt(r['rmsd']):>10}{jac:>9}"]
        L += [f"  {'FUSED (all three)':<24}{fmt(ctx['fused_cosine'][ci]):>9}"
              f"{fmt(cosine_distance(ctx['fused_cosine'][ci])):>10}{'-':>9}"
              f"{fmt(ctx['fused_rmsd'][ci]):>10}{'-':>9}"]
        L += [""]

        # most divergent residues at this cutoff, by the chosen diff metric
        if args.top > 0:
            mi = METRIC_KEYS.index(args.diff_metric)
            mlabel = metrics[mi][1]
            k = ctx["keep"][ci]
            if np.any(k):
                d = ctx["diffs"][mi, ci][k]
                lab = ctx["labels"][k]
                a = ctx["vals_A"][mi, ci][k]
                b = ctx["vals_B"][mi, ci][k]
                order = np.argsort(-np.abs(d))[:args.top]
                L += [f"  Most divergent residues by {mlabel} "
                      f"(B - A, largest |difference| first):"]
                L += [f"    {'residue':<14}{'A':>10}{'B':>10}{'B - A':>10}"]
                for j in order:
                    L += [f"    {str(lab[j]):<14}{a[j]:>10.3f}{b[j]:>10.3f}{d[j]:>+10.3f}"]
            else:
                L += ["  No residue is in contact in either system at this cutoff."]
            L += [""]

    # ---- combined ----
    L += [bar, "COMBINED OVER ALL CUTOFFS", bar, ""]
    L += [f"  Cutoff weighting: {ctx['cutoff_weight_scheme']} "
          f"({ctx['cutoff_weight_note']}).",
          "  Every across-cutoff average below uses these weights.",
          ""]
    L += ["  Mean cosine similarity per metric (weighted average over cutoffs):"]
    for mkey, mlabel, _, _ in metrics:
        L += [f"    {mlabel:<24}{fmt(ctx['per_metric_index'][mkey]):>9}"]
    L += ["",
          f"  Overall similarity index (avg of per-metric) = "
          f"{fmt(ctx['overall_index'])}",
          f"  Overall difference       (1 - similarity)    = "
          f"{fmt(ctx['overall_difference'])}",
          ""]
    L += ["  Fused index per cutoff (probability + lifetime + weighted lifetime",
          "  z-scored together, one score per cutoff):",
          f"    {'cutoff':>8}{'n_used':>8}{'similarity':>12}{'difference':>12}"
          f"{'weight':>10}"]
    for ci, cutoff in enumerate(cutoffs):
        L += [f"    {cutoff:>8.0f}{ctx['fused_n'][ci]:>8d}"
              f"{fmt(ctx['fused_cosine'][ci]):>12}"
              f"{fmt(cosine_distance(ctx['fused_cosine'][ci])):>12}"
              f"{ctx['cutoff_w'][ci]:>10.3f}"]
    L += [f"    {'':>8}{'':>8}{'':>12}{'sum':>12}"
          f"{float(np.sum(ctx['cutoff_w'])):>10.3f}"]
    L += [""]
    L += [bar,
          f"  FUSED SIMILARITY INDEX  = {fmt(ctx['fused_index'])}"
          f"    (1 = identical, 0 = unrelated)",
          "",
          f"  >>> DIFFERENCE SCORE    = {fmt(ctx['difference_score'])}"
          f"    (0 = identical, larger = more different)",
          f"      angular distance    = {fmt(ctx['difference_angular'])}"
          f"    (a true metric, in [0, 1])",
          "",
          f"  Verdict: {interpret_distance(ctx['difference_score'])}",
          bar,
          ""]
    if ctx["cutoff_weight_scheme"] != "uniform":
        L += [f"  For reference, weighting all cutoffs equally would give",
              f"  difference score = {fmt(ctx['difference_score_uniform'])} "
              f"({interpret_distance(ctx['difference_score_uniform'])}).",
              "  A large gap between the two means the two ligands agree at long",
              "  range but differ in close contact (or the reverse), which is worth",
              "  reading off the per-cutoff table above.",
              ""]
    L += ["  DIFFERENCE SCORE = 1 - fused similarity index, i.e. the cosine",
          "  distance between the two fused per-residue contact profiles,",
          f"  averaged over cutoffs with the '{ctx['cutoff_weight_scheme']}' weights",
          "  listed above. Bands: <=0.10 near-identical, <=0.25 broadly",
          "  similar, <=0.50 partially similar, <=0.75 substantially different,",
          "  >0.75 essentially unrelated. Because the fused vectors are z-scored",
          "  they can be anti-correlated, so this score can exceed 1; the angular",
          "  distance is bounded in [0, 1] and is the safer choice for ranking",
          "  many pairs.",
          "",
          "  Why the cutoffs are not weighted equally by default: 3-4 A is direct",
          "  contact (H-bond, vdW), while 8 A only means proximity and can hold a",
          "  water layer in between. The cutoffs are also nested, so the loose ones",
          "  partly repeat the strict ones. The weighting is a deliberate choice,",
          "  not a measurement -- compare two ligand pairs only when both were",
          "  scored with the same --cutoff-weight.",
          ""]
    return "\n".join(L) + "\n"


def fmt(x, nd=3):
    """Format a possibly-NaN float for the tables."""
    return "nan" if x is None or np.isnan(x) else f"{x:.{nd}f}"


def rmsd_section(ctx):
    """The LIGAND RMSD block of the summary: average per system, plus how it was got.

    Reported because the ligand RMSD says how much each ligand moved from its
    reference pose, which is context the contact scores do not carry: two ligands can
    have similar contact profiles while one of them is far less stably bound. The
    alignment provenance is printed with it because an RMSD measured on an unfitted
    trajectory means something different from one measured after fitting.
    """
    A, B, la, lb = ctx["A"], ctx["B"], ctx["label_a"], ctx["label_b"]
    L = ["  LIGAND RMSD (A, vs the reference frame of each run):"]

    if not (A["has_rmsd"] or B["has_rmsd"]):
        L += ["    not in either file -- both were written before "
              "residue_ligand_contacts.py",
              "    computed the ligand RMSD; re-run the analysis to get it.", ""]
        return L

    L += [f"    {'system':<22}{'mean':>9}{'sd':>9}{'min':>9}{'max':>9}{'ref frame':>11}"]
    for label, S in ((la, A), (lb, B)):
        if S["has_rmsd"]:
            L += [f"    {label[:21]:<22}{fmt(S['rmsd_mean']):>9}{fmt(S['rmsd_std']):>9}"
                  f"{fmt(S['rmsd_min']):>9}{fmt(S['rmsd_max']):>9}"
                  f"{S['rmsd_ref_frame']:>11d}"]
        else:
            L += [f"    {label[:21]:<22}{'not in file':>47}"]

    # How each RMSD was obtained. Mixing a fitted and an unfitted measurement makes
    # the two averages incomparable, so that case is called out rather than left for
    # the reader to spot.
    L += [""]
    for label, S in ((la, A), (lb, B)):
        if not S["has_rmsd"]:
            continue
        if S["fitted"]:
            how = (f"fitted by the analysis script on {S['n_align_atoms']} atoms "
                   f"('{S['align_selection']}')")
        else:
            how = "measured as-is (trajectory reported as already aligned)"
        L += [f"    {label}: {how}"]

    if A["has_rmsd"] and B["has_rmsd"] and A["fitted"] != B["fitted"]:
        L += ["    [warn] one run was fitted by the script and the other was not, so",
              "           the two averages are not measured the same way; compare them",
              "           only after re-running both the same way."]
    if A["has_rmsd"] and B["has_rmsd"]:
        delta = B["rmsd_mean"] - A["rmsd_mean"]
        L += [f"    mean difference ({lb} - {la}) = {delta:+.3f} A"]
    L += [""]
    return L


# ---------------------------------------------------------------------------
# per-cutoff two-column difference tables
# ---------------------------------------------------------------------------
def write_diff_tables(ctx):
    """One simple two-column file per cutoff: residue, contact difference (B - A).

    Only residues in contact in at least one system are listed.
    """
    args = ctx["args"]
    mi = METRIC_KEYS.index(args.diff_metric)
    mlabel = ctx["metrics"][mi][1]
    paths = []
    for ci, cutoff in enumerate(ctx["cutoffs"]):
        k = ctx["keep"][ci]
        lab = ctx["labels"][k]
        d = ctx["diffs"][mi, ci][k]
        if args.sort == "absdiff":
            order = np.argsort(-np.abs(d))
        else:
            order = np.arange(len(d))
        path = os.path.join(args.outdir, f"diff_{cutoff:g}A.txt")
        with open(path, "w") as fh:
            fh.write(f"# Contact difference at cutoff {cutoff:g} A\n")
            fh.write(f"# metric: {mlabel}\n")
            fh.write(f"# difference = B - A, where A = {ctx['label_a']}, "
                     f"B = {ctx['label_b']}\n")
            fh.write(f"# positive = higher in B; negative = higher in A\n")
            fh.write(f"# residues listed: {len(d)} (in contact in A or B); "
                     f"order: {args.sort}\n")
            fh.write(f"# residue numbering: {ctx['resid_source_note']}\n")
            fh.write(f"# residue  difference\n")
            for j in order:
                fh.write(f"{str(lab[j]):<16}{d[j]:>+12.6f}\n")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# machine-readable outputs
# ---------------------------------------------------------------------------
def save_csv(ctx):
    args = ctx["args"]
    path = os.path.join(args.outdir, "similarity.csv")
    with open(path, "w") as fh:
        fh.write(f"# npz_a,{ctx['npz_a']}\n")
        fh.write(f"# npz_b,{ctx['npz_b']}\n")
        fh.write(f"# label_a,{ctx['label_a']}\n")
        fh.write(f"# label_b,{ctx['label_b']}\n")
        fh.write(f"# lifetime_units,{ctx['life_unit']}\n")
        fh.write(f"# contact_threshold,{args.contact_threshold:g}\n")
        fh.write(f"# ignore_double_zero,{ctx['ignore_dz']}\n")
        fh.write(f"# cutoffs_compared,{' '.join(f'{c:g}' for c in ctx['cutoffs'])}\n")
        fh.write(f"# cutoff_weight_scheme,{ctx['cutoff_weight_scheme']}\n")
        fh.write(f"# cutoff_weights,"
                 f"{' '.join(f'{w:.6f}' for w in ctx['cutoff_w'])}\n")
        fh.write(f"# n_residues_compared,{ctx['n_common']}\n")
        fh.write(f"# residue_numbering,{ctx['resid_source_note']}\n")
        for tag, S in (("a", ctx["A"]), ("b", ctx["B"])):
            if S["has_rmsd"]:
                fh.write(f"# ligand_rmsd_mean_{tag},{S['rmsd_mean']:.6f}\n")
                fh.write(f"# ligand_rmsd_std_{tag},{S['rmsd_std']:.6f}\n")
                fh.write(f"# ligand_rmsd_ref_frame_{tag},{S['rmsd_ref_frame']}\n")
                fh.write(f"# ligand_rmsd_fitted_by_script_{tag},{S['fitted']}\n")
        if ctx["cutoff_note"]:
            fh.write(f"# cutoff_note,{ctx['cutoff_note']}\n")
        if ctx["residue_note"]:
            fh.write(f"# residue_note,{ctx['residue_note']}\n")
        # cutoff_weight repeats per row so a reader can reproduce the across-cutoff
        # averages from this file alone.
        wof = {float(c): w for c, w in zip(ctx["cutoffs"], ctx["cutoff_w"])}
        fh.write("metric,cutoff,n_used,cosine,distance,angular,pearson,rmsd,jaccard,"
                 "cutoff_weight\n")
        for r in ctx["rows"]:
            jac = "" if np.isnan(r["jaccard"]) else f"{r['jaccard']:.6f}"
            fh.write(f"{r['metric']},{r['cutoff']:g},{r['n_used']},{r['cosine']:.6f},"
                     f"{r['distance']:.6f},{r['angular']:.6f},{r['pearson']:.6f},"
                     f"{r['rmsd']:.6f},{jac},{wof[r['cutoff']]:.6f}\n")
        for ci, c in enumerate(ctx["cutoffs"]):
            fc = ctx["fused_cosine"][ci]
            fh.write(f"fused,{c:g},{ctx['fused_n'][ci]},{fc:.6f},"
                     f"{cosine_distance(fc):.6f},{angular_distance(fc):.6f},,"
                     f"{ctx['fused_rmsd'][ci]:.6f},,{ctx['cutoff_w'][ci]:.6f}\n")
        fh.write("\n# summary\n")
        for m, v in ctx["per_metric_index"].items():
            fh.write(f"# mean_cosine_{m},{v:.6f}\n")
        fh.write(f"# overall_similarity_index,{ctx['overall_index']:.6f}\n")
        fh.write(f"# overall_difference,{ctx['overall_difference']:.6f}\n")
        fh.write(f"# fused_similarity_index,{ctx['fused_index']:.6f}\n")
        fh.write(f"# difference_score,{ctx['difference_score']:.6f}\n")
        fh.write(f"# difference_angular,{ctx['difference_angular']:.6f}\n")
        fh.write(f"# fused_similarity_index_uniform,"
                 f"{ctx['fused_index_uniform']:.6f}\n")
        fh.write(f"# difference_score_uniform,"
                 f"{ctx['difference_score_uniform']:.6f}\n")


def save_npz(ctx):
    rows, metrics = ctx["rows"], ctx["metrics"]
    mkeys = [m[0] for m in metrics]

    def grid(field):
        return np.array([[next(r[field] for r in rows
                               if r["metric"] == mk and r["cutoff"] == float(c))
                          for c in ctx["cutoffs"]] for mk in mkeys])

    np.savez(
        os.path.join(ctx["args"].outdir, "similarity.npz"),
        # (n_metrics, n_cutoffs) score grids
        metrics=np.array(mkeys),
        cutoffs=ctx["cutoffs"],
        cosine=grid("cosine"), distance=grid("distance"), angular=grid("angular"),
        pearson=grid("pearson"), rmsd=grid("rmsd"), jaccard=grid("jaccard"),
        n_used=grid("n_used"),
        # fused, per cutoff
        fused_cosine=np.array(ctx["fused_cosine"]),
        fused_distance=np.array([cosine_distance(c) for c in ctx["fused_cosine"]]),
        fused_rmsd=np.array(ctx["fused_rmsd"]),
        fused_n=np.array(ctx["fused_n"]),
        # headline scalars
        overall_index=ctx["overall_index"],
        overall_difference=ctx["overall_difference"],
        fused_index=ctx["fused_index"],
        difference_score=ctx["difference_score"],
        difference_angular=ctx["difference_angular"],
        # cutoff weighting: the weights that produced the across-cutoff averages,
        # plus the equal-weight score for reference
        cutoff_weight_scheme=ctx["cutoff_weight_scheme"],
        cutoff_weights=np.asarray(ctx["cutoff_w"]),
        fused_index_uniform=ctx["fused_index_uniform"],
        difference_score_uniform=ctx["difference_score_uniform"],
        # per-residue detail: (n_metrics, n_cutoffs, n_common)
        values_A=ctx["vals_A"], values_B=ctx["vals_B"], diffs=ctx["diffs"],
        keep=ctx["keep"],
        resids=ctx["resids"], resnames=ctx["resnames"], segids=ctx["segids"],
        labels=ctx["labels"],
        # provenance
        npz_a=ctx["npz_a"], npz_b=ctx["npz_b"],
        label_a=ctx["label_a"], label_b=ctx["label_b"],
        lifetime_units=ctx["life_unit"],
        contact_threshold=ctx["args"].contact_threshold,
        ignore_double_zero=ctx["ignore_dz"],
        # structure reconciliation: what was actually compared, and why
        n_residues_compared=ctx["n_common"],
        cutoff_note=ctx["cutoff_note"] or "",
        residue_note=ctx["residue_note"] or "",
        resid_source_note=ctx["resid_source_note"],
        resid_offset=ctx["args"].resid_offset,
        # ligand RMSD of each system, copied through from the two contact files so
        # this file is self-contained
        ligand_rmsd_mean_a=ctx["A"]["rmsd_mean"],
        ligand_rmsd_mean_b=ctx["B"]["rmsd_mean"],
        ligand_rmsd_std_a=ctx["A"]["rmsd_std"],
        ligand_rmsd_std_b=ctx["B"]["rmsd_std"],
        ligand_rmsd_ref_frame_a=ctx["A"]["rmsd_ref_frame"],
        ligand_rmsd_ref_frame_b=ctx["B"]["rmsd_ref_frame"],
        ligand_rmsd_fitted_a=ctx["A"]["fitted"],
        ligand_rmsd_fitted_b=ctx["B"]["fitted"],
        ligand_rmsd_a=(ctx["A"]["ligand_rmsd"] if ctx["A"]["ligand_rmsd"] is not None
                       else np.array([])),
        ligand_rmsd_b=(ctx["B"]["ligand_rmsd"] if ctx["B"]["ligand_rmsd"] is not None
                       else np.array([])),
    )


# ---------------------------------------------------------------------------
# plots -- contacted residues only, only for the chosen cutoffs
# ---------------------------------------------------------------------------
def make_plots(ctx, plot_idx):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib is not installed; skipping plots "
              "(pip install matplotlib).")
        return

    args = ctx["args"]
    metrics, cutoffs = ctx["metrics"], ctx["cutoffs"]
    written = []

    for ci in plot_idx:
        cutoff = cutoffs[ci]
        k = ctx["keep"][ci]
        n_keep = int(np.count_nonzero(k))
        if n_keep == 0:
            print(f"[warn] cutoff {cutoff:g} A: no residue in contact in either "
                  f"system; nothing to plot.")
            continue
        lab = ctx["labels"][k]
        x = np.arange(n_keep)
        # With only contacted residues left the set is small enough to label
        # every bar in most cases.
        step = max(1, n_keep // 60)

        # ---- scatter: one panel per metric ----
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.0),
                                 squeeze=False)
        for mi, (mkey, mlabel, _, _) in enumerate(metrics):
            ax = axes[0][mi]
            a = ctx["vals_A"][mi, ci][k]
            b = ctx["vals_B"][mi, ci][k]
            ax.scatter(a, b, s=14, alpha=0.7, color="tab:blue")
            lim = max(a.max(), b.max(), 1e-9)
            ax.plot([0, lim], [0, lim], "k--", lw=0.8)   # y = x reference
            ax.set_xlim(0, lim * 1.05)
            ax.set_ylim(0, lim * 1.05)
            ax.set_xlabel(f"{ctx['label_a']}")
            ax.set_ylabel(f"{ctx['label_b']}")
            ax.set_title(mlabel)
        fig.suptitle(f"{ctx['label_a']} vs {ctx['label_b']}  --  cutoff {cutoff:g} A "
                     f"({n_keep} contacted residues)")
        fig.tight_layout()
        out = os.path.join(args.outdir, f"scatter_{cutoff:g}A.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        written.append(out)

        # ---- per-residue difference bars: one row per metric ----
        fig, axes = plt.subplots(len(metrics), 1,
                                 figsize=(max(8, n_keep * 0.22), 3.0 * len(metrics)),
                                 squeeze=False, sharex=True)
        for mi, (mkey, mlabel, _, _) in enumerate(metrics):
            ax = axes[mi][0]
            d = ctx["diffs"][mi, ci][k]
            ax.bar(x, d, color=np.where(d >= 0, "tab:red", "tab:blue"),
                   width=0.85, edgecolor="none")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlim(-0.5, n_keep - 0.5)
            ax.set_ylabel(f"{mlabel}\n({ctx['label_b']} - {ctx['label_a']})")
        # Tick labels are the residue labels themselves (RESNAME+RESID from the
        # topology), so the axis shows real residue numbers rather than bar indices.
        axes[-1][0].set_xticks(x[::step])
        axes[-1][0].set_xticklabels(lab[::step], rotation=90, fontsize=7)
        axes[-1][0].set_xlabel("Residue (name + number from the topology; "
                               "in contact in at least one system)")
        fig.suptitle(f"Per-residue difference at cutoff {cutoff:g} A   "
                     f"red: {ctx['label_b']} higher, blue: {ctx['label_a']} higher")
        fig.tight_layout()
        out = os.path.join(args.outdir, f"diff_{cutoff:g}A.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        written.append(out)

    # ---- across-cutoff heatmap (a summary, not per-residue) ----
    if not args.no_heatmap:
        data = np.array([[next(r["cosine"] for r in ctx["rows"]
                               if r["metric"] == m[0] and r["cutoff"] == float(c))
                          for c in cutoffs] for m in metrics])
        data = np.vstack([data, np.asarray(ctx["fused_cosine"])])
        mlabels = [m[1] for m in metrics] + ["FUSED (all three)"]
        n_rows = data.shape[0]
        fig, ax = plt.subplots(figsize=(1.4 * len(cutoffs) + 2, 1.0 * n_rows + 2))
        im = ax.imshow(data, cmap=args.cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cutoffs)))
        # The weight each cutoff carries in the headline is put on the tick, so the
        # figure cannot be read as if all columns counted equally.
        ax.set_xticklabels([f"{c:g}\n(w={w:.2f})"
                            for c, w in zip(cutoffs, ctx["cutoff_w"])])
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(mlabels)
        ax.set_xlabel("cutoff (A), with its weight in the combined score")
        ax.set_title(f"Cosine similarity of contact profiles\n"
                     f"difference score = {fmt(ctx['difference_score'])} "
                     f"(cutoff weighting: {ctx['cutoff_weight_scheme']})")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, fmt(data[i, j], 2), ha="center", va="center",
                        color="white" if data[i, j] < 0.6 else "black", fontsize=9)
        fig.colorbar(im, ax=ax).set_label("cosine similarity")
        fig.tight_layout()
        out = os.path.join(args.outdir, "similarity_heatmap.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        written.append(out)

    if written:
        print(f"Saved plots     -> {len(written)} file(s) in {args.outdir}/")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (StructureError, FileNotFoundError) as err:
        # Expected, actionable failures: report them plainly without a traceback.
        print(f"\nERROR: {err}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
