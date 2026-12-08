# Exposure, not generalization — analysis code

Code accompanying *"Exposure, not generalization: how training-set overlap and benchmark composition
shape what a co-folding benchmark measures."*

The manuscript's claim is that a co-folding benchmark's accuracy is set by how much of it sits in the
model's training set, and that the usual proxies (sequence identity, release date, ligand similarity)
measure resemblance rather than membership. This repository contains the analysis and the per-case
tables; the 1,356 predicted poses are release assets for tag `v1.2.0`; the same material is in the
Zenodo deposit.

## Layout

```
scripts/                    40 analysis scripts, grouped by role below
data/                       the 226-complex table, per-case metadata and derivatives
data/aggregate/             JSON outputs behind every table and figure
results/D4_membership/      intermediate JSON the statistics scripts read
results/D3_channel_matrix/  the three-arm table, reported in section 2.7
results/M1_exposure_matched/ the crossover fit
```

`data/aggregate/seed44_check.csv` and `data/aggregate/pdbbind_core_check.csv` are the per-case
source data behind SI S14 and S15.

Two archives are **not** here, because they are model output rather than code and total 70 MB:

| asset (tag `v1.2.0`) | contents | cases |
|---|---|---|
| `EA_predictions.tar.gz` | Boltz-2, no-alignment and full-alignment arms | 450 |
| `EA_third_party_poses.tar.gz` | Chai-1 (canonical and ligand-order permutation, 456) and Protenix (canonical and ligand-order permutation, 450) | 906 |

They are prepared as release assets, not repository history. Each unpacks under `runs/`, so

```
tar -xzf EA_predictions.tar.gz
tar -xzf EA_third_party_poses.tar.gz
```

beside a clone gives `runs/out`, `runs/out_msa`, `runs/chai_out` and `runs/protenix_out_msa`, which is
the layout the scoring scripts walk. Checksums are in `SHA256SUMS`.

## Setup

```
python -m pip install -r requirements.txt
```

Written and run under Python 3.10. Only numpy, scipy, rdkit and gemmi are needed to recompute a
number; matplotlib, statsmodels, scikit-learn and pandas appear in the exploratory scripts.

## Paths

Nothing is hard-coded. Three environment variables set where the scripts look, each with a relative
default so that a fresh clone runs from the repository root:

| variable | default | what it points at |
|---|---|---|
| `D4_ROOT` | `.` | working directory holding `results/`, `out/`, prediction directories |
| `D4_WORK` | `legacy` | older project directory, only the scripts imported from it need this |
| `D4_OUT` | `out` | where scans and intermediate files are written |

Two scripts that read the OpenFold3 index take `D4_INDEX_DB` and `D4_INDEX_DB_AWS` for the SQLite
paths, because the index itself is 4 GB and lives in the AWS Open Data registry rather than here.

## Which script produces what

**Membership.** `_d4_schema.py` dumps the index schema; `_d4_chain2.py` applies OpenFold3's own
`remove_chains_with_CA_gaps` rule to get chain-level labels; `_d4_check.py` and `_d4_gapcheck2.py`
are the consistency checks; `_gap_fallback.py` resolves the four chains whose author numbering
differs from the label numbering. `_d4_pilot.py` is the first pass over the 226 complexes.

**Main statistics.** `_d4_final.py` produces the membership table behind Table 2. `_d4_strat.py`
gives the three-way stratification. `_mh_final.py` is the Mantel–Haenszel odds ratio stratified by
ligand-size tertile. `w1_tost.py` is the per-arm equivalence table. `w4_subset.py` is the
same-subset check. `d4_rd.py` is the sharp regression discontinuity at the cutoff. `dose_adjust.py`
asks whether the date effect survives adjustment for dose; `crossover_logistic.py` fits the
crossover as an interaction. `r3_verify.py` holds the cluster bootstrap, the denominators and the
median check.

**Scoring.** `26_analyze.py` is the reference estimator: Kabsch superposition on the Cα atoms common
to prediction and crystal, ligand RMSD as the minimum over element-consistent bijections. `common.py`
holds the shared I/O and the statistics helpers. `_msa_eval_full.py` scores both arms over the whole
benchmark. `_three_arm_disk.py` builds the three-arm table. `prot_rmsd.py` and `prot_multi.py` are
the protein-level readouts. `pocket_rmsd.py` is the pocket-level sensitivity. `conf_control.py`
tests whether the gradient is explained by intrinsically easier proteins.

**Prospective set.** `K_prospective__802_eval2.py` turns poses into per-complex RMSD with residue
correspondence; `prospective_panel.py` does the strata and trend tests.

**Robustness.** `pose_swap_scan.py` and `pose_swap_pilot.py` implement the pose-swap design;
`r01_scan.py` and `r01_scan2.py` check how different sibling crystal poses are, v2 fixing two
artefacts of v1. `d3_ptx40.py` and `ptx_arms.py` audit which Protenix arm a prior table used.

**Figures and tables.** `make_d4_fig4.py` (dose), `make_d4_fig5.py` (ranking),
`make_si_tables.py` (source-data tables). The remaining figure scripts live with the manuscript
sources, since they also draw the non-D4 panels.

Most scripts print to stdout and write JSON into `data/aggregate/`; none needs a GPU, and none needs
model weights.

**Second benchmark (S15).** `pdbbind_core_prepare.py` builds YAML inputs from a local PDBbind
v2013 core-set download; `pdbbind_core_run.sh` runs Boltz-2 at seed 42; `pdbbind_core_score.py`
writes `pdbbind_core/rmsd.csv`. The raw PDBbind structures are not redistributed (PDBbind terms),
so this path starts from a user-supplied `D4_PDBBIND` directory. The scored per-case table is
`data/aggregate/pdbbind_core_check.csv`.

## What runs out of the box, and what does not

The statistics scripts read only the JSON and CSV versioned here, so a clone plus
`pip install -r requirements.txt` is enough:

```
python scripts/_d4_final.py      # Table 2
python scripts/_mh_final.py      # Mantel-Haenszel odds ratio
python scripts/d4_rd.py          # cutoff discontinuity
python scripts/r3_verify.py      # cluster bootstrap
python scripts/_three_arm_disk.py
python scripts/prospective_panel.py
python scripts/make_d4_fig4.py
python scripts/make_d4_fig5.py
```

The scoring scripts are a different matter. `_msa_eval_full.py`, `prot_rmsd.py`, `prot_multi.py`,
`pocket_rmsd.py`, `conf_control.py` and `K_prospective__802_eval2.py` walk prediction directories
(`runs/out`, `runs/out_msa`, `runs/protenix_out_msa`, …) that hold thousands of structures. Unpack
the two release archives, lay them out as `runs/`, and point `D4_ROOT` at the directory containing
`runs/`, `results/` and `data/`. `_d4_chain2.py` and `_d4_schema.py` additionally need the OpenFold3
index (`D4_INDEX_DB`), which is not redistributed here because it is 4 GB and already public.

A short table of what each script needs:

| needs | scripts |
|---|---|
| only this repository | the nine above, plus `w4_subset.py`, `_d4_strat.py`, `_dose2.py`, `dose_adjust.py`, `crossover_logistic.py`, `make_si_tables.py` |
| the release poses unpacked into `runs/` | `_msa_eval_full.py`, `prot_rmsd.py`, `prot_multi.py`, `pocket_rmsd.py`, `conf_control.py`, `K_prospective__802_eval2.py`, `pose_swap_pilot.py`, `r01_scan2.py` |
| the OpenFold3 index | `_d4_schema.py`, `_d4_chain2.py`, `_d4_check.py`, `_d4_gapcheck2.py`, `_gap_fallback.py` |

## Scoring convention

A pose is correct at ≤ 2 Å ligand RMSD. Superposition uses only the residues present in both
prediction and crystal, and the ligand RMSD is the minimum over all element-consistent one-to-one
atom assignments, so it is invariant to atom order and to symmetric equivalents. Hydrogens are
excluded. `26_analyze.py` is the implementation of record; anything that disagrees with it is the
bug.

## Data and licences

Benchmark complexes are PDB entries and remain under the PDB's terms of use. The redistributed poses
are model output: Boltz-2 (MIT), Protenix (Apache-2.0), Chai-1 (Chai Discovery community licence,
non-commercial). No model weights are included and none are needed.

Code is MIT licensed; see `LICENSE`.

## Citation

See `CITATION.cff`. If you use the tables rather than the code, cite the paper and the deposit.

## Contact

For questions about the code or data, contact xiaoxj007@outlook.com.
