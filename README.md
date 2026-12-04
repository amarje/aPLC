# aPLC
Geometry-based, residue-wise Analysis of Protein–Ligand Contact for MD trajectories. The programe computes per-residue contact occupancy for each ligand, then compares two ligands bound to the same protein and returns a single dissimilarity score, with readable per-residue tables. Built on MDAnalysis and matplotlib.

# Analysis of Protein-Ligand Contact — methods

Notation used throughout, for one protein residue at one cutoff:

| symbol | meaning |
|---|---|
| `F` | number of **analysed** frames (after `--start/--stop/--stride`) |
| `C` | number of analysed frames in which the residue is in contact |
| `N` | number of contact **episodes** (appearances) |
| `dt` | effective time per analysed frame in ps = `trajectory dt × stride` |

---

## 1. The contact rule

A residue is **in contact** in a frame, at cutoff `r`, if **any** of its heavy atoms
is within `r` of **any** ligand heavy atom.

- **Heavy atoms only.** Both selections get `and not name H* and not type H`
  appended, so every cutoff is a heavy-atom-to-heavy-atom distance.
- **PBC-aware.** Distances come from `capped_distance` with the per-frame box
  (`ts.dimensions`), so contacts across periodic images count.
- **One pass, all cutoffs.** Every cutoff is evaluated from the same pass, which
  makes the results strictly **nested**: in contact at 3 Å implies in contact at 4 Å
  and above. Probability therefore rises monotonically with cutoff, and so does
  `n_used` in the comparison.

Per frame the script builds a boolean state array `cur_contact[cutoff, residue]` and
accumulates from it. That is the only place the trajectory is touched.

---

## 2. The three per-residue metrics

### 2.1 Contact probability

```
probability = C / F                         in [0, 1]
```

The fraction of analysed frames spent in contact — an **occupancy**. It says nothing
about whether that time was one long visit or many brief ones.

### 2.2 Number of appearances (episodes)

`N` counts **rising edges** of the contact state: frames where the residue is in
contact *now* and was not in contact in the *previous analysed frame*.

```python
num_events += (cur_contact & ~prev_contact)
```

`prev_contact` starts as all-`False`, so a residue already in contact in the first
analysed frame contributes one episode.

There is **no smoothing and no minimum episode length**. A contact that drops out for
a single frame and returns is counted as **two** episodes, not one. With `--stride > 1`
this matters more, because sub-stride flickering is invisible while stride-scale
flickering still splits episodes.

### 2.3 Contact lifetime

The **mean episode duration** — total contact time divided by the number of episodes:

```
lifetime_frames = C / N          (defined as exactly 0 when N = 0)
lifetime_ps     = lifetime_frames × dt
```

Both are stored. `lifetime_ps` is the one to use when comparing runs saved at
different time steps; it is all zeros when `dt` is unknown (the script warns, and
`compare_contacts.py` falls back to frames with a warning of its own).

Worked example — `F = 100` frames, residue in contact for `C = 60` of them:

| episodes `N` | lifetime (frames) | reading |
|---|---|---|
| 1 | 60.0 | one continuous visit |
| 3 | 20.0 | three visits of ~20 frames |
| 20 | 3.0 | transient, flickering contact |

All three have **identical probability** (0.60). Lifetime is what separates them,
which is why both are reported.

### 2.4 Weighted lifetime

```
weight                   = ln(N + 1)                 (natural log)
weighted_lifetime_frames = ln(N + 1) × lifetime_frames
weighted_lifetime_ps     = ln(N + 1) × lifetime_ps
```

`N + 1` keeps the weight finite and non-zero at `N = 1` (`ln 2 ≈ 0.693`); the log
compresses large episode counts so a residue with 200 episodes does not outrank one
with 20 by a factor of ten.

**Read this metric as "episode duration, adjusted for how often the contact
recurs".** At a *fixed episode duration*, more recurrences score higher:

| `N` | lifetime | weighted lifetime |
|---|---|---|
| 1 | 20 | 0.69 × 20 = **13.9** |
| 3 | 20 | 1.39 × 20 = **27.7** |
| 10 | 20 | 2.40 × 20 = **47.9** |

**Caveat, worth knowing before you rank residues by it.** The docstrings describe the
intent as ranking contacts that recur many times *above* contacts that are long-lived
but rare. The multiplicative form does not do that when **total occupancy** is held
fixed, because `lifetime = C/N` shrinks faster than `ln(N+1)` grows. With `C = 60`:

| episodes `N` | lifetime | weighted lifetime |
|---|---|---|
| 1 | 60 | 0.69 × 60 = **41.6** |
| 6 | 10 | 1.95 × 10 = **19.5** |
| 20 | 3 | 3.04 × 3 = **9.1** |

So at equal total contact time the *single long visit* still wins. In practice
weighted lifetime behaves as a **lifetime-dominated** quantity, with the log factor
breaking ties among contacts of similar episode duration. It is a useful third view
of the data, but it is not an "recurrence beats persistence" score. Nothing in the
code depends on the stronger claim — the comparison treats all three metrics
symmetrically — so this is a labelling caveat, not a bug.

### 2.5 Censoring at the trajectory ends

Episodes that are already running at the first analysed frame, or still running at the
last, are cut short by the analysis window rather than by the physics. Their true
duration is longer than recorded, so lifetimes are slightly **underestimated** for
long-lived contacts, and more so on short trajectories. No correction is applied.

### 2.6 Ligand RMSD (not a per-residue metric)

Per analysed frame, over ligand **heavy atoms**, against a reference frame (the first
analysed frame by default, or `--rmsd-ref-frame N`):

```
rmsd(t) = sqrt( mean_i | x_i(t) - x_i(ref) |^2 )
```

with **no superposition of the ligand onto itself**, so this measures displacement
*and* conformational change together — not an internal-conformation RMSD.

Whether it means anything depends on alignment, which is why the script **demands an
explicit yes/no answer before it computes anything**:

- **protein aligned = yes** → measured on the coordinates as they are.
- **protein aligned = no** → each frame is first superposed on the reference frame.
  The least-squares rotation that best fits `--align-selection` (default `name CA`)
  onto the reference is computed, then applied to the ligand, and the RMSD is measured
  on those fitted coordinates. This is what `gmx trjconv -fit rot+trans` would have
  done beforehand.

Either way the reported RMSD is ligand motion **relative to the protein**, not
tumbling of the complex. A trajectory that is in fact unfitted but declared aligned
gives an RMSD dominated by that tumbling — hence no default answer.

The **contact metrics are computed from the raw coordinates and the periodic box in
both cases**, so they are unaffected by the fitting. The array
`fitted_by_script` records which path was taken.

The ligand RMSD is **not part of the difference score**. Its average is reported in
the comparison summary as context, because two ligands can hold very similar contacts
while one of them is far less stably bound.

---

## 3. How `compare_contacts.py` computes the difference

Order of operations: **validate → reconcile → align → mask → score → fuse**.

### 3.1 Before any arithmetic

Every score below is meaningless if the two files describe different things, so
structure is checked first:

1. **Per file** (`validate_file`) — required arrays present, and *every* array's
   shape consistent with that file's own `n_cutoffs` / `n_res` / `n_frames`; cutoffs
   unique, finite, positive. A truncated or hand-edited `.npz` is rejected here.
2. **Cutoffs** (`reconcile_cutoffs`) — identical lists are used as-is; differing
   lists fall back to the **intersection** under `--on-cutoff-mismatch {ask,common,error}`.
   No shared cutoff is fatal. Arrays are then sliced so axis 0 follows `cutoffs`.
3. **Residues** (`check_residue_sets`) — same count *and* same `(segid, resid)` keys
   required; a mismatch is a **hard error** unless `--allow-residue-subset`.
4. **Alignment** (`align_residues`) — residues paired by `(segid, resid)`. Duplicate
   keys are a hard error, because they would silently mis-pair residues (the failure
   mode of a multi-chain protein read from a `.gro`, which carries no chain column).

Whatever had to be reconciled is recorded as `cutoff_note` / `residue_note` and
propagated to the summary, CSV and `.npz`, so a reduced comparison can never hide
itself.

### 3.2 The double-zero mask

By default a residue is scored at a given cutoff only if it is in contact in **A or
B**:

```python
keep = (|a| > 1e-12) | (|b| > 1e-12)
```

Without this, the non-contacting bulk of the protein — hundreds of `0 vs 0` residues —
is counted as perfect agreement, and every score is inflated toward "identical".
`--include-double-zero` restores that behaviour.

One mask per cutoff, derived from **probability**. Lifetime and weighted lifetime are
zero exactly where probability is zero (a residue in contact for ≥1 frame always has
≥1 episode), so the same mask is correct for all three metrics. `n_used` reports the
surviving count and **grows with cutoff**.

Effect of masking, by measure: cosine and Jaccard are mathematically unchanged; RMSD
**rises** (the same error averaged over fewer residues); Pearson and the fused index
**drop** and become far more discriminating.

### 3.3 The similarity measures

For each metric × cutoff, on the kept residues, with `a` = system A's per-residue
vector and `b` = system B's:

| measure | formula | reads as |
|---|---|---|
| **cosine** | `a·b / (‖a‖‖b‖)` | profile shape **and** relative magnitude; 1 = same direction |
| **distance** | `1 − cosine` | 0 = identical, larger = more different |
| **angular** | `arccos(cosine) / π` | same information, bounded in [0, 1], a true metric |
| **Pearson r** | `corrcoef(a, b)` | linear correlation after centring each vector |
| **RMSD** | `sqrt(mean((a − b)²))` | typical per-residue disagreement, in the metric's own units |
| **Jaccard** | `\|A∩B\| / \|A∪B\|` | probability only — do the two ligands contact the *same residues*? |

Details that matter:

- **Cosine ignores overall scale.** Doubling every value in `b` leaves cosine at 1.
  That is deliberate — it isolates *which residues* are engaged and in what
  proportion — but it means cosine alone cannot see a uniformly stronger binder. RMSD
  is the scale-sensitive companion.
- **Jaccard** thresholds probability at `--contact-threshold` (default 0.5) and
  compares the resulting **sets**, ignoring how strongly each residue is contacted.
  It is computed on the **full** residue set, *before* masking — double-zero residues
  fall below threshold in both systems, so they never enter the union and the mask
  would not change the result.
- **Degenerate cases** are handled explicitly rather than producing NaN noise:
  both vectors all-zero → cosine 1.0 (identical); exactly one all-zero → 0.0; empty
  selection or zero variance → NaN, which is then skipped by `nanmean`.
- Only `prob` gets a Jaccard; it is `nan` for the two lifetime metrics and printed as
  `-`.

### 3.4 Two ways the measures are aggregated

**Per-metric index** (the simple route):

```
per_metric_index[m] = weighted mean over cutoffs of cosine[m, cutoff]
overall_index       = mean of the three per-metric indices
overall_difference  = 1 − overall_index
```

The mean over cutoffs is **weighted** — see §3.6. This averages three separate scores,
so it cannot see whether the *same* residues are responsible for the agreement in each
metric.

**Fused index** (the headline route) — described next.

### 3.5 How the metrics are fused

The problem: probability lives in [0, 1] while weighted lifetime can run to hundreds
of frames. Concatenating them raw would let weighted lifetime dominate the cosine
entirely. So each metric is **z-scored on a pooled scale** before fusion.

For one cutoff, over the kept residues:

**Step 1 — pooled z-score, per metric** (`zscore_pair`). Both systems are
standardised with **one shared** mean and standard deviation, computed on the
concatenation of A and B:

```python
pooled = concatenate([a, b])
za = (a - pooled.mean()) / pooled.std()
zb = (b - pooled.mean()) / pooled.std()
```

Pooling is the important part. Z-scoring each system separately would erase any
genuine difference in overall magnitude between them — each would be recentred onto
its own mean — and the comparison would become vacuous. A shared scale puts the three
metrics in comparable units while preserving A-vs-B differences. Standardisation uses
the **kept** residues only, so dropped co-zeros do not drag the mean and std.
`std = 0` yields all zeros.

**Step 2 — build one long vector per system.** Per residue the three z-scores are
stacked, then flattened over residues:

```python
vecA = column_stack([za_prob, za_life, za_wlife]).ravel()
# -> [prob_r0, life_r0, wlife_r0, prob_r1, life_r1, wlife_r1, ...]
```

Length `3 × n_kept`. The interleaving is cosmetic — cosine only requires both
vectors use the *same* ordering.

**Step 3 — one cosine per cutoff, then a weighted average over cutoffs.**

```
fused_cosine[cutoff] = cosine(vecA, vecB)
fused_index          = Σ w[cutoff] · fused_cosine[cutoff]        (Σ w = 1)
```

This is a **single** number reflecting all three metrics *jointly*, per residue —
which is what distinguishes it from `overall_index`, three scores averaged
separately. The weights `w` are the subject of §3.6.

### 3.6 Weighting the cutoffs

The per-cutoff scores are **not** combined with equal weight by default. Two reasons:

1. **The cutoffs mean different things.** 3–4 Å is direct contact — hydrogen bonds,
   van der Waals surfaces touching. 8 Å only says the residue is *in the
   neighbourhood*, a separation that comfortably accommodates a water layer. Counting
   them as equal evidence about how a ligand engages a pocket is hard to defend.
2. **The cutoffs are nested.** Contact at 3 Å implies contact at 8 Å (§1). So the
   permissive cutoffs partly *re-measure* the strict ones while adding loosely
   associated residues, and those extra residues tend to agree between any two
   ligands sharing a pocket. Equal weighting therefore lets the least discriminating
   cutoffs inflate the apparent similarity — which is why `fused_cosine` usually rises
   monotonically with cutoff.

`--cutoff-weight` selects the scheme (`CUTOFF_WEIGHTS`). Weights are normalised over
the cutoffs **actually compared**, so a scheme means the same thing whether six
cutoffs survived reconciliation or two:

| scheme | formula | 3 Å | 4 Å | 5 Å | 6 Å | 7 Å | 8 Å | 3+4 Å share |
|---|---|---|---|---|---|---|---|---|
| `uniform` | `w ∝ 1` | .167 | .167 | .167 | .167 | .167 | .167 | 33 % |
| **`inverse`** (default) | `w ∝ 1/r` | .274 | .205 | .164 | .137 | .117 | .103 | **48 %** |
| `inverse-square` | `w ∝ 1/r²` | .401 | .225 | .144 | .100 | .074 | .056 | 63 % |

(Values for the default six cutoffs; they change if a different `--cutoffs` list was
analysed, since normalisation is over the cutoffs present.)

The effect is not cosmetic. With per-cutoff fused cosines rising 0.945 → 0.990 across
3–8 Å, `uniform` gives a difference score of 0.026 while `inverse-square` gives 0.036
— roughly 40 % larger.

Three things this weighting deliberately does **not** do:

- **It is not derived from the data.** Choosing `1/r` over `1/r²` is a modelling
  prior, not a measurement, and nothing in a single comparison can validate it. That
  is why the scheme is an explicit option, is echoed in the summary header, and is
  recorded in `similarity.csv` (`cutoff_weight_scheme`, plus a `cutoff_weight` column
  per row) and `similarity.npz` (`cutoff_weight_scheme`, `cutoff_weights`).
- **It does not adapt per ligand pair.** Weights depend only on the cutoff values, so
  two comparisons run with the same `--cutoff-weight` remain on the same yardstick and
  can be ranked against each other. Weights driven by, say, each pair's own ligand
  RMSD would break that. **Compare scores only across runs that used the same
  scheme.**
- **It does not replace the equal-weight number.** Whenever the scheme is not
  `uniform`, the summary also prints the uniform-weighted difference score. A wide gap
  between the two is itself informative: it means the two ligands agree at long range
  but differ in close contact, or the reverse. The per-cutoff table (with a `weight`
  column) shows which.

A blunter alternative achieving much of the same intent: run
`residue_ligand_contacts.py --cutoffs 3 4` and compare only those. The weighting is
the softer version — it keeps the long-range information visible in the tables while
demoting it in the headline.

### 3.7 The headline: similarity → difference

```
DIFFERENCE SCORE = 1 − fused_index
angular distance = arccos(fused_index) / π
```

The reported headline is a **difference**, not a similarity: **0 = identical, larger
= more different**. Verdict bands (`interpret_distance`):

| difference score | verdict |
|---|---|
| ≤ 0.10 | near-identical interaction profiles |
| ≤ 0.25 | broadly similar, minor differences |
| ≤ 0.50 | partially similar, clear differences |
| ≤ 0.75 | substantially different interaction profiles |
| > 0.75 | essentially unrelated interaction profiles |

**Why an angular distance is reported alongside.** Z-scoring centres the vectors, so
they can be genuinely *anti*-correlated — cosine goes negative and `1 − cosine`
exceeds 1, breaking the [0, 1] reading of the bands. `arccos(cos)/π` stays bounded in
[0, 1] and satisfies the triangle inequality, so it is the safer choice when
**ranking many pairs** against each other.

### 3.8 "I just want the difference" — where does the cutoff come in?

A fair question, and the answer is that the cutoff is **not** an extra step the
comparison adds. It is part of what a contact probability *is*.

Take the example: residue 100 has probability 0.6 with ligand A and 0.8 with ligand B,
so the difference is 0.2. Correct — and that is exactly what the script writes. But
note that 0.6 was never a bare number: probability is *the fraction of frames in which
a heavy atom of residue 100 lies within some distance of the ligand*. Change the
distance and the same trajectory gives a different value:

| cutoff | ligand A | ligand B | difference (B − A) |
|---|---|---|---|
| 3 Å | 0.15 | 0.30 | +0.15 |
| **4 Å** | **0.60** | **0.80** | **+0.20** |
| 6 Å | 0.90 | 0.95 | +0.05 |
| 8 Å | 1.00 | 1.00 | 0.00 |

All four rows describe the same two trajectories and the same residue. So "0.6" is
shorthand for "0.6 **at 4 Å**", and your 0.2 is a **4 Å difference**. The cutoff was
already present in the question; the script only declines to leave it implicit.

That is the whole reason the outputs are organised per cutoff.
`residue_ligand_contacts.py` evaluates all six cutoffs in a single pass, so each
residue carries six probabilities, and the comparison writes one diff file per cutoff.
The number from the example is in `diff_4A.txt`:

```
# Contact difference at cutoff 4 A
# metric: contact probability
# difference = B - A, where A = Ligand A, B = Ligand B
# residue  difference
ALA100            +0.200000
```

and the computation behind it is a plain subtraction — no z-scoring, no cutoff
weighting, no rescaling of any kind (the weighting of §3.6 touches only the combined
score):

```python
diffs = vals_B - vals_A          # per metric, per cutoff, per residue
```

**So: yes, the script does what you want.** Per-residue `B − A` differences are a
first-class output. If a single cutoff is all you care about, either read only
`diff_4A.txt`, or run the analysis with `--cutoffs 4` and there will be exactly one
probability per residue and one diff file.

**The similarity measures are a separate, optional layer.** Cosine, Pearson, RMSD and
Jaccard do not modify the per-residue differences above. They answer a different
question — *taking all ~300 residues at once, how similar are the two contact profiles
overall?* — by collapsing the whole per-residue vector into one number per metric per
cutoff, which is then fused into the single headline difference score. That is useful
for ranking many ligand pairs, and ignorable if you only want residue-level numbers:
in that case use `diff_<cutoff>A.txt` plus the "most divergent residues" tables in the
summary, and skip the score sections entirely.

Both views come from the same arrays, so they cannot disagree.

### 3.9 Per-residue differences

Sign convention everywhere — summary tables, `diff_<cutoff>A.txt`, and the bar plots:

```
difference = B − A          positive = higher in B, negative = higher in A
```

In the plots, **red = B higher, blue = A higher**. The `--top` most divergent
residues per cutoff are ranked by `|B − A|` on `--diff-metric` (default `prob`).
Contacted residues only, everywhere.

Residue labels are `RESNAME+RESID`, prefixed `SEGID:` when the topology carries a
segid — and the **resid is the topology's own residue number**, never a 1..N plot
index. If labels look as though they start at 1, a GROMACS `.tpr` renumbered the
residues from 1 across the whole system and the original PDB numbering was lost
before the comparison ever saw the data. Fix it at the source with
`residue_ligand_contacts.py --resid-from original.pdb` (handles gaps and per-chain
numbering) or `--resid-offset N`; to relabel existing `.npz` files without
re-reading the trajectory, `compare_contacts.py --resid-offset N` shifts both systems
equally, so alignment is unaffected. `resid_source` records which was used.

---

## 4. What the difference score does and does not capture

**Does:** which residues each ligand engages, in what proportion, how long each
contact lasts, how often it recurs — jointly, at every shared cutoff, over residues
that at least one ligand actually touches, with close cutoffs weighted above distant
ones (§3.6).

**Does not:**

- **Ligand RMSD / binding stability.** Reported separately in the summary header, by
  design. Contacts and pose stability are different questions.
- **Direction of change beyond sign.** The headline is a magnitude; use the per-residue
  `diff_<cutoff>A.txt` files and the top-divergence tables to see *which* residues and
  *which way*.
- **Absolute magnitude**, in the cosine terms — a uniformly stronger binder can score
  as "near-identical". Read the RMSD column and the scatter plots alongside.
- **Chemistry.** Contacts are geometric proximity only: no hydrogen bonds, no
  hydrophobic/polar typing, no energies.
- **More than two systems.** The comparison is strictly pairwise; there is no N-way
  matrix across many ligands.
- **Statistical uncertainty.** Single trajectories, no replicate handling, no error
  bars. A difference score of 0.30 is not tested against anything.
- **A cutoff weighting justified from the data.** `1/r` is a reasoned default, not a
  fitted one. Validating it would need a benchmark set of ligand pairs with known
  affinity differences, asking which scheme best recovers the ranking. Absent that,
  keep the scheme fixed across any set of comparisons you intend to rank.

---

## 5. Reproducibility

Both scripts record **provenance**, so a number can always be traced back:

- The contact `.npz` stores topology and trajectory paths, both selection strings, the
  heavy-atom filter, `stride/start/stop`, `dt_ps`, the alignment answer, whether the
  script fitted the trajectory, the align selection and atom count, the RMSD reference
  frame, and `resid_source`.
- The comparison writes both input paths, labels, units, thresholds, the mask setting,
  the cutoff-weighting scheme and the resulting weights, the residue-numbering note,
  both ligand-RMSD summaries, and any cutoff/residue reconciliation into
  `comparison_summary.txt`, `similarity.csv` and `similarity.npz`.
- `<name>_structure.txt` is generated from the `ARRAY_DOC` table that sits beside
  `save_npz`, so it cannot drift from what was actually written. **A new array must be
  added to both.**

Because the raw arrays are always saved, any of this can be re-analysed or re-plotted
without touching the trajectory again.
