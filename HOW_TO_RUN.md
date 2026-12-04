# How to run the protein–ligand contact analysis

A step-by-step guide to running the scripts. For what the numbers *mean* (metric
definitions, the fused score, cutoff weighting, caveats) see `README.md` or
`Methods_protein_ligand_contacts.docx`.

```
residue_ligand_contacts.py           one MD trajectory          ->  <name>.npz
residue_ligand_contacts_docking.py   receptor + N docked poses  ->  <name>.npz   (same layout)
compare_contacts.py                  two .npz files             ->  comparison_summary.txt + scores
```

Commands are PowerShell; the backtick `` ` `` is the line-continuation character (use
`\` in bash).

---

## Worked example: two ligands from MD

Two ligands, A and B, bound to the same protein pocket, each with its own topology and
trajectory:

| File | Role |
|---|---|
| `prot_ligA.tpr` | topology of the complex with ligand A |
| `prot_ligA.xtc` | trajectory of the complex with ligand A |
| `prot_ligB.tpr` | topology of the complex with ligand B |
| `prot_ligB.xtc` | trajectory of the complex with ligand B |

### Step 0 — install the dependencies (once)

```powershell
pip install MDAnalysis numpy matplotlib
```

matplotlib is only needed for plots; it is imported lazily, so the analysis runs
without it. A `.tpr`, `.gro` or `.pdb` all work as topology — but `.gro` carries no
chain column, so for a **multi-chain protein whose resids restart per chain**, use
`.tpr` or `.pdb`.

### Step 1 — find out what the ligand is actually called

The residue name in the topology is rarely the name you use in conversation. List the
residue names present (with counts), then stop:

```powershell
python residue_ligand_contacts.py --list-resnames -s prot_ligA.tpr -f prot_ligA.xtc
python residue_ligand_contacts.py --list-resnames -s prot_ligB.tpr -f prot_ligB.xtc
```

Suppose this prints, among the standard amino acids, a residue named `A` in the first
system and `B` in the second. Those are the names to pass to `-l`. Do this for both
systems — the two ligands need not share a residue name.

### Step 2 — analyse each trajectory once

Run the contact analysis separately per system. Answer `--protein-aligned` honestly:
if you have **not** already run `gmx trjconv -fit rot+trans` on the trajectory, the
answer is `no`, and the script fits each frame itself before measuring the ligand
RMSD. Omitting the flag makes the script ask interactively. (Contacts are computed
from the raw coordinates either way, so this answer never changes a contact number.)

```powershell
python residue_ligand_contacts.py `
    -s prot_ligA.tpr -f prot_ligA.xtc `
    -l A `
    --protein-aligned no `
    --rmsd-ref-frame 0 `
    -o ligA_out --name ligA

python residue_ligand_contacts.py `
    -s prot_ligB.tpr -f prot_ligB.xtc `
    -l B `
    --protein-aligned no `
    --rmsd-ref-frame 0 `
    -o ligB_out --name ligB
```

Each run writes two files:

- **`ligA_out/ligA.npz`** — every metric array shaped `(n_cutoffs, n_res)`, the
  cutoffs, residue identities, the per-frame ligand RMSD block, and full provenance
  (file paths, selection strings, heavy-atom filter, stride/start/stop, `dt_ps`, the
  alignment answer).
- **`ligA_out/ligA_structure.txt`** — a human-readable description of that `.npz`:
  this run's parameters, how to load it, and every array's shape, dtype and meaning.

Useful variations at this step:

| Situation | Add this |
|---|---|
| Quick test run on a long trajectory | `--stride 10` (analyse every 10th frame) |
| Discard an unequilibrated start | `--start 1000` |
| Analyse only the first part of the run | `--stop 5000` |
| A different set of cutoffs | `--cutoffs 3 4 5` |
| Two ligand copies, or an unusual selection | `-l LIG UNK` or `--ligand-selection "segid HET and not protein"` |
| The trajectory is already fitted | `--protein-aligned yes` |
| Fit on the backbone instead of CA | `--align-selection "backbone"` |
| The trajectory is split across files | `-f part1.xtc part2.xtc part3.xtc` |
| Protein is not selected by `protein` | `--protein-selection "..."` |

> **Residue numbering — read this before you interpret residue labels.**
> A GROMACS `.tpr` renumbers residues from 1 across the whole system, so the original
> PDB numbering is lost. If your labels look as though the protein starts at residue 1,
> that is what happened. Fix it at the source:
>
> - `--resid-from original.pdb` — **preferred**. Takes resids and segids from the PDB
>   the system was built from; handles numbering gaps and per-chain numbering, and
>   hard-errors on any residue-count or resname mismatch.
> - `--resid-offset 20` — only correct when the numbering is contiguous.
>
> The two are mutually exclusive; which one was used is recorded in the `.npz` as
> `resid_source`.

```powershell
python residue_ligand_contacts.py `
    -s prot_ligA.tpr -f prot_ligA.xtc -l A `
    --protein-aligned no --resid-from original.pdb `
    -o ligA_out --name ligA
```

### Step 3 — check the two datasets are comparable

Optional but cheap. Validates both files, prints the verdict, and exits without
writing anything:

```powershell
python compare_contacts.py -a ligA_out/ligA.npz -b ligB_out/ligB.npz --check-only
```

If the two files have different cutoff lists, the script offers to use the common
ones (`--on-cutoff-mismatch {ask,common,error}`). Different residue sets are a hard
error unless you pass `--allow-residue-subset`.

### Step 4 — compare them

```powershell
python compare_contacts.py `
    -a ligA_out/ligA.npz -b ligB_out/ligB.npz `
    --label-a "Ligand A" --label-b "Ligand B" `
    --plot-cutoffs 4 5 `
    --top 15 `
    -o compare_A_vs_B
```

Running `python compare_contacts.py` with no arguments also works: it prompts for the
two `.npz` paths and for the plot cutoffs. Everything else has a sensible default.

This writes, into `compare_A_vs_B/` (default `comparison_output/`):

- **`comparison_summary.txt`** — the main report, also printed to the screen. Header
  (paths, frame counts, dt, units, thresholds, cutoff-weighting scheme, residue
  numbering, ligand RMSD for both systems, structure notes if anything was
  reconciled), then one section per cutoff (per-metric table, fused row, most
  divergent residues), then a combined section with the weights, the difference
  score, the verdict, and the uniform-weighted score for reference.
- **`diff_3A.txt`, `diff_4A.txt`, …** — one per cutoff, two columns: residue label and
  contact difference **B − A** for `--diff-metric`, contacted residues only. The file
  to read for plain per-residue numbers.
- **`similarity.csv`** — every measure per metric × cutoff plus the fused rows, each
  with its cutoff weight, provenance as `#` comments. Opens in Excel.
- **`similarity.npz`** — score grids, headline scalars, cutoff weighting, both
  ligand-RMSD summaries, and per-residue `values_A` / `values_B` / `diffs` / `keep`.
- **`scatter_4A.png`, `diff_4A.png`, …** — only for the cutoffs you asked for, plus
  `similarity_heatmap.png` (skip with `--no-heatmap`). Only residues in contact in at
  least one system are shown.

### Step 5 — read the result

Example combined section of a summary:

```
COMBINED  (cutoff weighting: inverse, w ∝ 1/r)
  cutoff      3 A     4 A     5 A     6 A     7 A     8 A
  weight    0.274   0.205   0.164   0.137   0.117   0.103
  fused     0.712   0.804   0.869   0.921   0.958   0.981

  DIFFERENCE SCORE      0.155     ->  broadly similar, minor differences
  angular distance      0.128
  uniform-weighted      0.126
```

How to read it, in order:

1. **The headline.** 0.155 is in the "broadly similar, minor differences" band — the
   two ligands engage essentially the same pocket residues.

   | difference score | verdict |
   |---|---|
   | ≤ 0.10 | near-identical interaction profiles |
   | ≤ 0.25 | broadly similar, minor differences |
   | ≤ 0.50 | partially similar, clear differences |
   | ≤ 0.75 | substantially different interaction profiles |
   | > 0.75 | essentially unrelated interaction profiles |

2. **The per-cutoff row is where the story is.** The fused cosine climbs from 0.712 at
   3 Å to 0.981 at 8 Å: same neighbourhood, but the close, direct contacts differ
   noticeably. Some rise is expected because the cutoffs are nested, but a gradient
   this steep is real.
3. **The two headline numbers.** 0.155 weighted vs 0.126 uniform — the weighted score
   is larger, confirming the disagreement is concentrated at the close cutoffs.
4. **Now go to the detail.** Read the 4 Å section of the summary and `diff_4A.txt` to
   find which residues account for the difference and in which direction. Then check
   the ligand RMSD block in the header: if one ligand's pose is far less stable, that
   may be the cause rather than a genuinely different binding mode.

### Step 6 — useful follow-ups

All of these re-run in seconds, because no trajectory is read again:

| Question | Option for `compare_contacts.py` |
|---|---|
| Does the weighting choice drive my conclusion? | `--cutoff-weight uniform` |
| What if I only care about direct contact? | `--cutoff-weight inverse-square`, or re-run step 2 with `--cutoffs 3 4` |
| Rank by lifetime rather than occupancy | `--diff-metric life` (or `wlife`) |
| Order the diff files by size of change | `--sort absdiff` |
| Change the Jaccard contact threshold | `--contact-threshold 0.3` |
| Score the whole protein, not just contacts | `--include-double-zero` |
| Compare runs saved at different time steps | nothing to do — `--lifetime-units ps` is the default and is dt-independent |
| Relabel residues without re-reading the trajectory | `--resid-offset 20` (labels only; never affects scoring) |
| Plots for every cutoff, or none at all | `--plot-cutoffs all` / `--plot-cutoffs none` |
| Reproduce a number six months from now | read the `#` provenance block at the top of `similarity.csv` |

> Difference scores are only comparable across runs that used the same
> `--cutoff-weight`, `--cutoffs`, `--lifetime-units` and double-zero handling.

---

## Alternative producer: docking poses instead of a trajectory

`residue_ligand_contacts_docking.py` replaces Step 2 when your input is docking output:
one receptor `.pdb` plus one `.pdb` per docked pose of the **same** ligand. Each pose
plays the role of one frame. The output `.npz` has the same layout, so Steps 3–6 are
unchanged.

```powershell
# find the ligand / receptor residue names
python residue_ligand_contacts_docking.py --list-resnames -r receptor.pdb

# verify every pose file is the same molecule (same atoms, same order), then stop
python residue_ligand_contacts_docking.py -r receptor.pdb -L "poses/ligA_*.pdb" --check-only

# run it -- quote the wildcard; the script expands it itself
python residue_ligand_contacts_docking.py -r receptor.pdb -L "poses/ligA_*.pdb" `
    -o ligA_out --name ligA
python residue_ligand_contacts_docking.py -r receptor.pdb -L "poses/ligB_*.pdb" `
    -o ligB_out --name ligB

# then compare exactly as in Step 4
python compare_contacts.py -a ligA_out/ligA.npz -b ligB_out/ligB.npz
```

| Situation | Add this |
|---|---|
| Pose files contain more than the ligand | `--ligand-selection "resname LIG"` |
| RMSD against the crystal ligand, not pose 0 | `--rmsd-ref-file crystal_ligand.pdb` |
| RMSD against a different pose | `--rmsd-ref-pose 3` (index into the sorted pose list) |
| Keep the file order given instead of sorting | `--no-sort` |
| Different cutoffs / receptor selection | `--cutoffs 3 4 5`, `--protein-selection "..."` |
| Renumber receptor residues | `--resid-from original.pdb` or `--resid-offset N` |

Things to know:

- **Ligand identity check.** If any pose differs from the first (atom count, names,
  elements, resname or order), the script names the file, explains the difference,
  and exits with code **3** without writing anything. There is no override.
- **No box, no time.** Distances are plain Euclidean, `dt_ps = 0`, and
  `compare_contacts.py` will print `[warn] dt_ps missing/zero` and fall back to frames.
  That is expected, not a bug.
- **Probability = fraction of poses**, not fraction of simulation time. Lifetimes are
  not kinetic quantities here. With 20 poses the resolution is 0.05. Prefer comparing
  docking against docking rather than docking against MD.
- Exit codes: 3 = ligand mismatch, 2 = other actionable error, 130 = Ctrl-C.

---

## Quick reference

```powershell
python residue_ligand_contacts.py --help
python residue_ligand_contacts_docking.py --help
python compare_contacts.py --help
```
