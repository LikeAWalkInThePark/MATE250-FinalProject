# Strain Engineering of Silicon Electronic Structure

MATE 250 final project, San José State University, December 2026.

**Authors:** Mouhanad Alkallas, Stephen Reagin, Shweta Velankar, John Rine

This branch, [`stephen`](https://github.com/sfreagin/MATE250-FinalProject/tree/stephen), is a public copy of the group repository [LikeAWalkInThePark/MATE250-FinalProject](https://github.com/LikeAWalkInThePark/MATE250-FinalProject). It keeps the group calculation workflow and adds a rerunnable analysis of the finished strain calculations.

## Report and slides

- [Final report](https://drive.google.com/file/d/1IU6MV9rSMlM7cVO4bWCEmUy592aazMkC/view?usp=sharing)
- [Final presentation](https://drive.google.com/file/d/1XdGoB6wNJYUAIHhsl293ty70ZIfBCHvj/view?usp=sharing)

The report appendix points at the parent repository. The calculation inputs, outputs, and analysis used for that report are on this branch.

## Research question

How does ±2% hydrostatic strain change the crystal structure, band gap, and band structure of crystalline silicon, and what do those changes imply for conductivity?

Five hydrostatic strain states were applied to a 2-atom diamond-cubic silicon cell: −2%, −1%, 0%, +1%, and +2%. The production results in the report use the reference lattice parameter `a0 = 5.4695 Å`.

## Methods

Plane-wave DFT was run in Quantum ESPRESSO. HSE06 supplied the total energies and mesh gaps. Band structures and Γ–X effective masses used PBE eigenvalues evaluated on the saved HSE06 charge density.

| Parameter | Value |
| --- | --- |
| Code | Quantum ESPRESSO `pw.x`, GPU build |
| Cell | 2-atom primitive FCC cell, `ibrav = 0` |
| Pseudopotential | SG15 ONCV, `Si_ONCV_PBE-1.2.upf` |
| Strain | Hydrostatic scaling of all lattice vectors |
| `ecutwfc` | 45 Ry for `nqx = 3`; 60–70 Ry for `nqx = 4` |
| `ecutrho` | `4 × ecutwfc` |
| k-mesh | 6×6×6 Monkhorst-Pack |
| Exact-exchange grid | `nqx = 3`, with `nqx = 4` as a check |
| Relaxation | Fixed cell (`cell_dynamics = 'none'`), ions free to move |

`orchestrate.py` generated the inputs from `ReferenceFiles/`, submitted the GPU jobs, and collected the stage results. The HSE k-mesh must be a multiple of `nqx`, so 6×6×6 is the production mesh even though a denser mesh would sample the conduction-band minimum more closely.

## Main results

The production settings are HSE06, `nqx = 3`, 45 Ry, and 6×6×6. The `nqx = 4` series follows the same strain trends.

- **Hydrostatic strain keeps the cell cubic.** The lattice constant runs from 5.3601 Å at −2% to 5.5789 Å at +2%, and the Si–Si distance runs from 2.3210 Å to 2.4157 Å.
- Among the five cells, **0% has the lowest HSE06 total energy.** Compression costs less energy than the matching tension: +1% raises the energy by 19.2 meV/cell, while −1% raises it by 2.1 meV/cell.
- **The gap widens from compression to tension.** The HSE06 mesh gap rises from 1.274 eV at −2% to 1.387 eV at 0% and 1.482 eV at +2%, about 50 meV per 1% strain. The PBE path gap shows the same trend: 0.477 eV, 0.590 eV, and 0.690 eV.
- The valence-band maximum stays at Γ and the conduction-band minimum stays near 0.83 of Γ–X at every strain. **Hydrostatic strain shifts the gap without splitting the six Δ valleys.**
- **Along Γ–X, the longitudinal electron mass stays near** `0.96 mₑ`**.** The light-hole mass falls from `0.228 mₑ` at −2% to `0.191 mₑ` at +2%, and the heavy-hole mass rises from `0.344 mₑ` to `0.365 mₑ`.
- With carrier density and scattering time held fixed, the light-hole directional conductivity is 0.915 of the unstrained value at −2% and 1.093 at +2%. Including the exponential dependence of intrinsic carrier density on the gap changes the recommendation: −2% is preferred for higher intrinsic conductivity, and +2% is preferred for lower leakage and lighter light holes.

The HSE06 mesh gap is an upper bound on the indirect gap, because the 6×6×6 mesh does not place a k-point on the conduction-band minimum. The PBE path gap is the smaller series and is used for the plotted bands, not as the HSE06 gap.

## Repository layout

```text
.
├── orchestrate.py
├── ReferenceFiles/
│   ├── Si_ONCV_PBE-1.2.upf
│   ├── hse_cal/
│   └── vcrelax/
├── generated_runs/
│   ├── stage_1.* /          cutoff sweep
│   ├── stage_2_kpoint/     k-point sweep
│   ├── stage_3_vcrelax/    fixed-cell relaxation
│   ├── stage_5_final_scf/  final HSE06 SCF
│   ├── stage_6_bands/      PBE band paths
│   ├── ground_state_a0/    relaxed-a0 series on this branch
│   └── results/            tables written by orchestrate.py
├── analysis/
│   ├── analyze.py
│   ├── notes.md
│   ├── tables/
│   └── figures/
└── .orchestrate_state.json
```

`analysis/` is the analysis added on this branch. The report figures correspond to:

- `analysis/figures/structure_vs_strain.png`
- `analysis/figures/energy_vs_strain_final_scf.png`
- `analysis/figures/gap_vs_strain.png`
- `analysis/figures/band_structures.png`
- `analysis/figures/effective_mass_vs_strain.png`
- `analysis/figures/relative_conductivity_vs_strain.png`

`generated_runs/ground_state_a0/` is extra work on this branch. It relaxes a PBE lattice constant, `a0 = 5.4768 Å`, and repeats the HSE06 SCF at the five strains. Those results are stored in `analysis/tables/ground_state_a0.csv` and are kept separate from the report figures, which use `a0 = 5.4695 Å`.

## Reproduce the analysis

The finished Quantum ESPRESSO outputs are already in `generated_runs/`. Rebuild the tables, figures, and notes with:

```bash
conda activate phonopy-221
python analysis/analyze.py
```

The script writes:

```text
analysis/tables/*.csv
analysis/figures/*.png
analysis/notes.md
```

`analysis/notes.md` is a data summary generated from the current outputs. It is overwritten each time the script runs.

Useful tables:

| File | Contents |
| --- | --- |
| `analysis/tables/structure_vs_strain.csv` | Lattice constant and Si–Si distance |
| `analysis/tables/final_scf_vs_strain.csv` | Final HSE06 energy and mesh gap |
| `analysis/tables/gap_vs_strain.csv` | Mesh gap and band-path gap |
| `analysis/tables/band_edges.csv` | VBM, CBM, and path gap |
| `analysis/tables/effective_mass.csv` | Γ–X and Γ–L masses and conductivity ratios |
| `analysis/tables/ground_state_a0.csv` | Relaxed-a0 series |

## Calculation workflow

The group workflow is still available if the calculations need to be regenerated.

```bash
# Generate the cutoff sweep
python3 orchestrate.py

# Generate and submit with Slurm
python3 orchestrate.py --submit

# After a stage finishes, analyze it and prepare the next stage
python3 orchestrate.py --continue --submit
```

Stage 1 scans `ecutwfc` from 30 to 80 Ry. Stage 2 scans the k-mesh from 6×6×6 to 14×14×14 at the selected cutoff. Stage 3 relaxes the ions at fixed strained lattice vectors. Later stages repeat the selected SCF and compute the band path.

`orchestrate.py` uses `STAGE1_ENERGY_TOL_RY = 1.0e-4` and `STAGE2_ENERGY_TOL_RY = 1.0e-2`. The selected cutoff is the larger value in the first adjacent pair that meets the cutoff tolerance. The selected k-mesh is 6×6×6 for every strain and both `nqx` values.

```bash
# View running and pending jobs
squeue -u "$USER"

# See saved convergence choices
cat .orchestrate_state.json

# Recover the state file from directories already in generated_runs/
python3 orchestrate.py --recover-state
```

Before continuing to the next stage, confirm that every expected calculation has a finished Quantum ESPRESSO output with a final total energy.

## Limitations

- The 6×6×6 mesh does not sample the conduction-band minimum, so the absolute HSE06 gap is high. The strain trend is the quantity used in the report.
- The plotted bands and effective masses are PBE eigenvalues on the HSE06 density. A hybrid band path would need a different Quantum ESPRESSO procedure or Wannier interpolation.
- The reference lattice comes from PBE, so the 0% cell is not exactly at the HSE06 equilibrium volume.
- The conductivity estimate holds carrier density and scattering time fixed, and it uses only the Γ–X path. The transverse electron mass is not available from that path.
- Spin-orbit coupling was not included.
- Seven of the ten Stage 3 `si.opt.out` files stop before `JOB DONE`. The reported energies and gaps come from the finished Stage 5 SCF and Stage 6 band-path runs.
- `generated_runs/results/bands_results.csv` still marks the Stage 6 jobs as missing. The finished band outputs are in `generated_runs/stage_6_bands/`.

## Authors and AI disclaimer

This repository contains the group calculations for the MATE 250 final project by Mouhanad Alkallas, Stephen Reagin, Shweta Velankar, and John Rine.

AI tools were used to support the research, including literature-review assistance through the SJSU King Library AI Research Assistant resources, proofreading of notes and narrative structure, drafting of the HPC orchestration scripts, and improvements to the reference Quantum ESPRESSO files and Python visualization scripts originally provided by the course lecturer.
