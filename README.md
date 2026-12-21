# AeroPulse

AeroPulse is a local-first turbofan prognostics and engineering project. A Python pipeline trains a gradient-boosted Remaining Useful Life (RUL) model on each of NASA's four C-MAPSS run-to-failure subsets (FD001 to FD004, 707 test engines in all), corrects the multi-condition subsets to sea level, and exports a SQLite database and a compact JSON file per subset. A second script, `engineering.py`, rebuilds a plausible engine from the sensor data: a real-gas cycle, a flow path sized by continuity, a through-flow CFD solution and a finite-element model of the last HPC disk. A single static page (`index.html`) reads both and presents the fleet through a Three.js cutaway twin built from those models, a Chart.js trend view, what-if sliders, an Engineering page and generated maintenance briefings. Everything runs on your machine: no cloud services, no API keys, no telemetry, and no CDN requests.

![AeroPulse demo: an engine wears from nominal to critical, then FD004 with a fan-wear what-if](docs/demo.gif)

Short on time? Read the [one-page summary](docs/AeroPulse-summary.pdf).

## Get the data

Download the C-MAPSS "Turbofan Engine Degradation Simulation" data set from the NASA Prognostics Data Repository (NASA Ames) or a mirror, and copy the twelve files into `data/`:

```
data/
├── train_FD001.txt  test_FD001.txt  RUL_FD001.txt
├── train_FD002.txt  test_FD002.txt  RUL_FD002.txt
├── train_FD003.txt  test_FD003.txt  RUL_FD003.txt
└── train_FD004.txt  test_FD004.txt  RUL_FD004.txt
```

`data/` is git-ignored. The pipeline checks every file it uses against `checksums.sha256` (it warns on a mismatch) and then checks the engine and row counts (it stops on a mismatch, so a truncated or mislabelled file cannot reach the model). If a file is missing, `pipeline.py` exits and names it.

## Run it

```bash
uv sync
uv run python pipeline.py --all        # or --dataset FD002; default is FD001
uv run python engineering.py           # writes twin_models.json (already committed)
uv run python -m http.server 8000
```

Then open <http://localhost:8000>. The page must be served over HTTP, because browsers block `fetch` from `file://`. `--all` takes about 2.5 minutes. The page opens on the subset you last chose (saved under `aeropulse-dataset`), and links can name one: `#control-room?set=FD004`.

Quality checks:

```bash
uv run mypy --strict pipeline.py engineering.py
uv run ruff check
```

## Publish it (GitHub Pages)

`.github/workflows/pages.yml` publishes only `index.html`, `vendor/`, `twin_models.json`, `model_comparison.json` and the JSON files in `site/`. Run it from the Actions tab after enabling Pages with "GitHub Actions" as the source. To refresh the published data, run `pipeline.py --all` and copy `aeropulse_data_FD00*.json` and `aeropulse_summary.json` into `site/`. The published site is public even when the repository is private. The page's Content Security Policy blocks other hosts; it still allows inline scripts, because the page is a single file.

## Results

Each subset is scored on the final recorded cycle of every test engine against its `RUL_FD00x.txt`, with identical model settings:

| Subset | Conditions | Fault modes | Test engines | RMSE | MAE | NASA score | Critical / Advisory / Nominal | Fan-side signature |
|---|---|---|---|---|---|---|---|---|
| FD001 | 1 | HPC | 100 | **14.67** | 11.03 | 359.7 | 16 / 21 / 63 | 0 |
| FD002 | 6 | HPC | 259 | **25.71** | 18.08 | 5588.4 | 54 / 42 / 163 | 0 |
| FD003 | 1 | HPC, fan | 100 | **18.49** | 13.93 | 793.3 | 14 / 21 / 65 | 33 |
| FD004 | 6 | HPC, fan | 248 | **27.89** | 20.75 | 5178.6 | 44 / 43 / 161 | 70 |

FD001 is unchanged from the first release. Without regime correction FD002 and FD004 scored 29.88 and 31.20. The NASA score is the PHM08 asymmetric score (late predictions cost exp(d/10) − 1, early ones exp(−d/13) − 1), computed against the same uncapped truth as RMSE.

### Model comparison (`model_comparison.json`)

RMSE in cycles on the same test engines, best per subset in bold. Rebuild with `uv run python compare_models.py` (about 2 minutes).

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Gradient boosting (used by AeroPulse) | **14.67** | **25.71** | 18.49 | 27.89 |
| Ridge regression | 17.50 | 28.12 | 19.56 | 30.12 |
| Neural network, same 18 features | 15.38 ± 0.12 | **25.71 ± 0.20** | 18.12 ± 0.12 | 27.34 ± 0.14 |
| Neural network, last 30 cycles of 14 sensors | 15.03 ± 0.21 | 27.52 ± 0.72 | **15.49 ± 0.33** | **27.01 ± 0.10** |

The network that sees 30 cycles of history does clearly better on FD003, slightly better on FD004 and worse on FD002, so no model wins everywhere. Networks have two hidden layers (64, 32), train for a fixed 30 epochs and are the mean of three random starts ± one standard deviation. That spread covers the random start only, not the choice of test engines. No setting was tuned on test engines. AeroPulse keeps gradient boosting on every subset.

### Engineering results (`twin_models.json`)

| Model | Result | Verification |
|---|---|---|
| Cycle (FD001 sea-level means) | Thrust 389 kN (87,500 lbf; C-MAPSS states a 90,000 lb class), OPR 37.9, BPR 8.44, T4 1563 K, TSFC 0.286 lb/(lbf·h), HPC η 0.847 | Thrust within 3 % of the class stated by Saxena et al. (2008) |
| Through-flow CFD | Core, bypass and intake channels; peak interior Mach 0.73 / 0.82 / 0.79 | Uniform-annulus error 1.34 %, 0.68 %, 0.34 % at 11, 21, 41 nodes (order 0.99); section Mach within 0.011 of the 1D design; grid change below 0.01 |
| HPC disk FEA (Inconel 718) | Peak von Mises 611.6 MPa at the bore, yield SF 1.65, burst margin 1.57 | Rotating and thermal disks match Timoshenko closed forms to 5e-6 and 3e-6 |

The CFD is inviscid and axisymmetric with no blade swirl or losses, and the FEA is a 1D disk with assumed geometry and material. Both are verified against closed-form answers; neither is validated against test data or fit for certification.

## Screenshots

![Home](docs/home-dark.jpg)

![Control Room, FD004](docs/control-room-FD004-dark.jpg)

## Project layout

```
aeropulse/
├── pyproject.toml
├── README.md
├── checksums.sha256        # SHA-256 of all twelve C-MAPSS files
├── data/                   # raw NASA files (not committed)
├── pipeline.py             # parse, regimes, features, model, export
├── engineering.py          # cycle, flow path, CFD, FEA -> twin_models.json
├── compare_models.py       # same data and scoring, three other models -> model_comparison.json
├── twin_models.json        # committed: deterministic engineering output
├── aeropulse_FD00x.db      # generated, not committed
├── aeropulse_data_FD00x.json
├── aeropulse_summary.json  # generated: one row per subset for the Home table
├── index.html              # single-page site and digital twin
├── site/                   # published copy of the generated JSON
├── docs/                   # demo clip, one-page summary, screenshots
└── vendor/                 # pinned local copies: Three.js r188, Chart.js 4.6.3
```

## Decisions

Choices made where the brief left room, kept as simple as possible:

- **Python version.** `requires-python = ">=3.12"`, with `.python-version` set to 3.13. Python 3.14 is available through uv, but 3.13 was already installed and has scikit-learn wheels.
- **Evaluation truth is uncapped.** RMSE and MAE compare final-cycle predictions with the raw values in `RUL_FD001.txt` (some above 125), as the brief says. Using capped truth would lower the RMSE a little.
- **`trueRul` in the JSON is capped at 125**, for both `fleetSnapshot` and `engineTrajectories`, so it plots on the same axis as the prediction.
- **Baselines** are the mean of each engine's first 5 recorded cycles of the raw sensor values. `_delta` is the 5-cycle rolling mean minus that baseline. The front end recomputes the same rolling mean from the exported arrays, so the chart, model and briefing agree. For example, unit 81's last-cycle EGT delta is +25.8 °R in both `fleetSnapshot` and the briefing.
- **Representative engines.** Each final health state had at least 5 engines (16 / 21 / 63), so no back-fill was needed. Ties on history length are broken by the lower `unitId`. Trajectories are ordered CRITICAL, ADVISORY, NOMINAL. The back-fill logic exists and prints a note if it is ever used.
- **Snapshot-only engines.** The fleet list shows every test engine (up to 259), but the schema only exports full cycle histories for the 15 representative engines. Selecting any other engine drives the twin and briefing from its last-cycle snapshot (predicted RUL, EGT and Ps30 deltas). The scrubber and chart are disabled for it, with a note. A "With full cycle history" filter lists the 15.
- **Briefing signals.** The JSON schema exports `s4_T50`, `s11_Ps30`, `s3_T30`, `s7_P30` and `s12_phi` histories but not `s20_W31` or `s21_W32`, so the briefing uses those five. The `s12_phi` baseline is computed in the browser with the same first-5-cycles rule. A move counts as real only above a noise floor on the 5-cycle mean (EGT 3 °R, Ps30 0.15 psia, T30 1.5 °R, P30 0.3 psia, phi 0.25).
- **Sensor units** follow Saxena et al. (2008), Table 2. BPR and htBleed are dimensionless and are labelled `ratio` and `count`.
- **Spool speeds.** The rotation speed uses `s8_Nf` and `s9_Nc`, normalised across the 15 exported trajectories (the fleet the page can see), then scaled by the physics spool ratio √θ · f^(1/3) (see Twin physics below). This replaces the brief's "multiplied by throttle", because spool speed does not scale linearly with fuel flow.
- **Glow colour** is blue above RUL 90, blends to amber at 60 (advisory threshold) and to red-orange at 25 (critical threshold). Glow brightness comes from a Stefan–Boltzmann (T⁴) term on the simulated T50 and T30 relative to the engine's own baseline, plus an RUL severity term.
- **Displayed EGT shift** = the recorded T50 delta (5-cycle mean minus baseline) + (simulated T50 − recorded T50). It equals the recorded delta whenever the sliders are neutral.
- **Snapshot-only engines** have no exported T30 or T50 history, so the physics model uses the subset's sea-level reference means (`meta.twinReference`) as stand-ins and shows "n/a" for spool speeds.
- **Particles**: 1,600 on wide screens and 900 below 600 px. They are hidden under `prefers-reduced-motion`, which also cuts rotation to 15 %. The render loop stops when the tab is hidden or the Control Room is not on screen.
- **Contact page** links to GitHub only. No email address is published, to avoid spam.
- **Generated files** (`aeropulse_FD00x.db`, `aeropulse_data_FD00x.json`, `aeropulse_summary.json`) are git-ignored, because the brief treats them as build outputs and `generatedAt` changes on every run.
- **Testing hook.** `index.html` exposes `window.__aeroTwin`, which gives read-only access to the current glow colour, clear colour, loop state and a particle sample for automated checks.

Added with the FD002–FD004 release (plan approved before the build):

- **One output per subset.** `aeropulse_data_FD00x.json` and `aeropulse_FD00x.db`, plus `aeropulse_summary.json` for the comparison table. Schema changes are additive only; the FD001 contract still validates.
- **Same model settings for every subset**, as the brief fixes them, so the comparison isolates the data. Per-subset tuning would lower FD002/FD004 error.
- **Regime correction.** K-means (k = 6, seed 42) on the standardised operating settings, fitted on training data, regimes renumbered by altitude. Every sensor is moved to the sea-level regime: x − mean(regime) + mean(regime 1). The JSON carries per-regime means so the page rebuilds raw values (accurate to 0.001) and shows both. Single-condition subsets have one regime and are unchanged.
- **All test engines shown**, including 259 on FD002 and 248 on FD004. Fifteen per subset keep full histories, as before.
- **No fault-mode claims.** C-MAPSS has no per-engine fault labels. The fan-side signature (P30 up more than 1.0 psia and BPR down more than 0.03, first 5 vs last 5 cycles) is shown as an indicator with its rule. It fires on 0 of 719 engines from the HPC-only subsets.
- **Fan-wear what-if.** Modelled as fan efficiency and flow modifiers, which is how C-MAPSS injects fan faults (Saxena et al., Table 1).
- **A fifth route, `#engineering`.** The brief named four routes. The cycle, CFD, FEA, fleet findings and risk register needed a page of their own, and the four original routes behave as before.
- **Geometry is reconstructed.** C-MAPSS publishes no dimensions. The fan tip radius is set to 1.55 m (a 90,000 lbf-class fan), and every other radius follows from continuity at stated design Mach numbers. `twin_models.json` is committed because it is deterministic and small (87 KiB).
- **Disk loads use as-flown values.** The FEA card scales its two linear load cases by the raw core speed and compressor exit temperature at the cycle's flight condition, not the sea-level-corrected ones, because the disk feels physical speed.
- **CFD particles are slowed 150 times** so they can be followed; their speed ratios and temperatures are the CFD values. The core particle share is raised to 35 % for visibility.

## Risk register

Scored before mitigation. The same table is on the Engineering page.

| Risk | Likelihood | Impact | Mitigation built | Evidence |
|---|---|---|---|---|
| Accuracy degrades on multi-condition data | High | High | Regime detection and correction to sea level, fitted on training data only | FD002 29.9 → 25.7, FD004 31.2 → 27.9 RMSE; six regimes match the published grid |
| Wrong or corrupted input files | Medium | High | SHA-256 check of all twelve files; hard check of engine and row counts; RUL rows must line up with test units | All hashes match; the truncated RUL copy among the uploads would be rejected |
| Fault mode claimed without labels | Medium | High | Fan-side signature shown as an indicator with its rule; briefing never diagnoses | 0 hits on 719 HPC-only engines |
| Engineering models give unphysical numbers | Medium | Medium | Closed-form and design-target checks; `engineering.py` stops if one fails | See Engineering results above |
| Late predictions are costly in service | Medium | High | NASA asymmetric score reported per subset | Results table |
| Large fleets slow the page | Medium | Medium | Lazy per-subset loading with caching; regime means instead of raw arrays; render loop pauses off-screen | Largest file 642 KiB |
| What-if read as model output | Medium | Medium | Simulation badge, banner and dashed lines; neutral sliders reproduce recorded values exactly | Automated check on every cycle of all 60 trajectories |
| Twin slow on weak GPUs | Low | Medium | Pixel ratio cap, fewer particles on small screens, reduced-motion support | Real-GPU frame rate not yet measured |

## Twin physics

With every slider at neutral, each relation returns the recorded value unchanged. Base values come from `twin_models.json`; the About page shows the same equations.

| Effect | Relation |
|---|---|
| Inlet temperature | θ = (T2 + ΔT) / T2 with T2 from the cycle's flight condition; temperatures × θ; spool speed × √θ; mass flow ∝ 1/√θ |
| Throttle (fuel-flow ratio f) | Spool speed ∝ f^(1/3); T50 = T2 + (T50,rec − T2) · f^(2/3); thrust ∝ f^(2/3) |
| HPC wear w | η_c = 0.847 · (1 − 0.05 w); T30 = T30,rec + (T30,rec − T24)(η_c0/η_c − 1); ΔT50 ≈ ΔT30; core flow × (1 − 0.03 w) |
| Fan wear w_f | η_f = 0.888 · (1 − 0.05 w_f); ΔT13 = (T13 − T2)(η_f0/η_f − 1); T24 × (1 + ΔT13/T13); ΔT50 = (1 + BPR) ΔT13 (cp,air/cp,gas) T5/(T45 − T5); BPR × (1 − 0.03 w_f)/(1 − 0.03 w) |
| Disk stress | σ = (N/N_ref)² σ_rotating + (G/G_ref) σ_thermal with G = 110 K + ΔT30; yield SF from temperature-dependent yield at each radius |
| Displayed RUL | Heuristic: predicted RUL × (1 − 0.6 w) × (1 − 0.4 w_f) |
| Glow brightness | 0.12 + 0.5 · (1 − RUL/125) + 1.5 · ((T50/T50,base)⁴ − 1) + 0.8 · ((T30/T30,base)⁴ − 1), clamped to [0, 1] |
| Airflow particles | Ride CFD streamlines at CFD speed × simulated mass-flow ratio, slowed 150 times; colour = CFD static temperature × simulated temperature ratio |
| Easing | First-order lag, τ = 0.1 s |

These are first-order relations for exploration, not a cycle deck.

## Design and QA

- **Design system:** the brief's colour tokens, plus text-safe variants (`--nominal-text`, `--advisory-text`, `--critical-text`, `--link`) so that badges and links pass WCAG AA in the light theme. The brief's light `#0284C7` on white is only 4.1:1.
- **Logo:** a fan-casing ring broken by a pulse trace. It is an inline SVG symbol, reused in the header, the footer and the favicon.
- **Header:** a segmented nav with the active route underlined, a data-status chip showing the generated date, and a theme icon button. Below 820 px it collapses into a disclosure menu (Esc closes it).
- **Footer:** brand blurb, Explore links, Project links into the About page, a Built-with list, and a bottom bar with © 2026 AeroPulse, the citation and the airworthiness disclaimer.
- **Fleet list keyboard support:** the list is a single Tab stop with a roving tabindex. Arrow keys, Home and End move between engines.
- **Dataset switcher:** a native radio group (arrow keys work), shown on Home and the Control Room, with the choice kept in the URL and in `localStorage`.
- **Automated QA** (Playwright and axe-core), run against the real exported JSON for all four subsets:
  - All 707 test engines show consistent RUL, state, EGT delta, fan-signature chip and recommendation.
  - Every cycle of all 60 exported trajectories was stepped: no NaN, and neutral sliders reproduce recorded T30 and T50 exactly. The fan-signature chip at the last cycle matches the pipeline for every trajectory.
  - All 16 slider-extreme combinations per subset give finite values and raise the Simulation banner.
  - axe-core reports 0 violations on all 5 routes in both themes.
  - No horizontal page overflow at 375 px on any route.
  - 0 console errors and 0 requests to other hosts.
  - The twin was checked with a software renderer; real-GPU frame rate was not measured.

## Limitations

- The data is simulated by NASA's C-MAPSS model. It is not real flight data.
- Accuracy falls on the multi-condition subsets. Regime correction removes level shifts but not the extra noise.
- The fan-side signature is a two-sensor rule with an unknown hit rate on true fan faults, because no engine is labelled.
- Engine geometry is reconstructed. The CFD and FEA are reduced-order models verified against closed-form solutions, not validated against test data.
- The what-if sliders combine first-order physics with a stated RUL heuristic. They are not model output.
- AeroPulse is a portfolio demonstration. It is not for airworthiness or maintenance decisions.

## Citation and data source

Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* Proceedings of the International Conference on Prognostics and Health Management (PHM08), Denver, CO.

Data: "Turbofan Engine Degradation Simulation Data Set" (C-MAPSS), NASA Ames Prognostics Data Repository. This is a US Government work and is in the public domain in the United States. The files used here were supplied by the project owner; their SHA-256 hashes are in `checksums.sha256`. The FD001 files are byte-identical to the copy mirrored at [github.com/hankroark/Turbofan-Engine-Degradation](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData), which states no licence of its own. If you download from another mirror, such as Kaggle, cite that mirror and its stated licence instead.

## Licences

| Component | Licence |
|---|---|
| scikit-learn | BSD-3-Clause |
| pandas | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| Three.js r188 (`vendor/three.module.js`, `vendor/three.core.js`) | MIT, see `vendor/LICENSE-three.txt` |
| Chart.js 4.6.3 (`vendor/chart.umd.js`) | MIT, see `vendor/LICENSE-chartjs.md` |

Engineering references: Walsh, P. P., & Fletcher, P. (2004), *Gas Turbine Performance*, 2nd ed.; Timoshenko, S., & Goodier, J. N. (1970), *Theory of Elasticity*, 3rd ed.
