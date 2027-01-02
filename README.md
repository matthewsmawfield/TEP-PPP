# Temporal Equivalence Principle: Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23704945.svg)](https://doi.org/10.5281/zenodo.23704945)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![Temporal Equivalence Principle: Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging](site/public/image.webp)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.10 (Pune)

**First published:** 29 October 2026 · **Last updated:** 2 January 2027
**Status:** Preprint  
**DOI:** [10.5281/zenodo.23704945](https://doi.org/10.5281/zenodo.23704945)  
**Website:** [https://mlsmawfield.com/tep/ppp/](https://mlsmawfield.com/tep/ppp/)  
**Paper Series:** TEP Series · Group B (II. Global Time Echoes: GNSS Atomic Clock Networks) · Paper 33 (`B33`)

## Abstract

<!-- Generated from site/components/00_abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

The Temporal Equivalence Principle (TEP) predicts that proper time behaves as a dynamical scalar field, producing spatially correlated fluctuations in distributed clock networks. Building on the multi-thousand-kilometre GNSS receiver clock covariance established in Papers 1–3 (pooled precise-clock scale near $\lambda_T \approx 4{,}200$ km, a band- and product-conditioned correlation length rather than a scalar Compton wavelength), this study extends the measurement onto orbiting satellite-pair geometries sharing no ground receiver or common-view geometry, audits independently acquired 2022 and 2023 European optical-clock campaigns, separates the signal from geodetic and instrumental confounds, and converts the spatial covariance into a deployment-ready navigation and timing prior.

In the cross-spectral phase-alignment observable $\cos(\arg \sum_f S_{ij}(f))$, precise receiver clocks recover $\lambda = 4{,}348$ km on COD and $4{,}076$ km on GFZ ($R² = 0.898$ and $0.955$, $25$–$27\sigma$ above phase-randomised nulls), while orbiting satellite clock pairs exhibit distance-structured phase alignment at $10.6$–$15.9\sigma$ and $26.4\sigma$ on a GPS×Galileo cross-constellation arm ($\lambda = 8{,}140 \pm 795$ km). On the ground, two-stage panel regression separates the zero-shared-satellite intercept from co-visibility ($\mathrm{PC} = -0.164$ at $10.8\sigma$, $-0.267$ with solar-time control; on the $195{,}666$ pair-day global precise sample, quartz–quartz stratification isolates the separated decay at $R² = 0.402$ versus $R² = 0.000$ on atomic–atomic pairs and recovers $\lambda_{\mathrm{joint}} = 3{,}120$ km via joint nonlinear least squares), preserves East–West anisotropy ($+0.130 \rightarrow +0.126$), and ranks the CMB dipole first among tested celestial axes ($300/300$ day-clustered bootstraps, though a phase-fitted solar-time template scores higher on held-out halves). Oscillator-class stratification separates bulk acoustic quartz resonators from localized atomic transitions: network-coupled coherent RMS is $2.99\times$ larger on quartz ($7.36\times$ station-median, $p = 0.0278$) with identical idiosyncratic noise ($1.01\times$), and lunar $M_2$ phase couples to metadata-verified quartz clocks (joint COD+GFZ permutation $z_{\mathrm{joint}} = +5.73\sigma, p_{\mathrm{joint}} = 0.0003$) while atomic standards remain null ($z_{\mathrm{joint}} = -0.87\sigma, p_{\mathrm{joint}} = 0.374$).

A frozen cross-campaign reanalysis of independently acquired 65-day 2023 European optical-fibre clock data and 44-day 2022 ROCIT data across NPL, LNE-OP/SYRTE, PTB, and INRIM (Steps 181, 181b, 181d) constrains static NPL–PTB frequency-ratio offsets to $-7.1 \pm 7.7\times 10^{-18}$ and confirms a $4.20\times$ remote-over-local sub-mHz $\tau_{\mathrm{DL}}$ excess in 2023 ($\rho = +0.865, p = 0.0056$ under HAC; simultaneous 4-clock baseline excess $6.87$–$8.39\times 10^{-18}$), while transparently diagnosing the 2022 $\tau_{\mathrm{DL}}$ scatter as $97.10\%$ NNLS clock-dominated ($\mathrm{SYRTE\text{-}Sr2}$ wander). Excluding $< 3$ h stub days yields a Holm-significant 2023 lunar $M_2$ feature on the $835.5$ km $\mathrm{PTB\text{-}Yb1E3}/\mathrm{INRIM\text{-}ITYb1}$ link ($32.1\times 10^{-18}$, $p_{\mathrm{Holm}} = 0.0060$ in 4-tide, $0.0330$ in 5-tide; $33.4\times 10^{-18}, p_{\mathrm{Holm}} = 0.0060$ at $\ge 4$ h; all $0$ km controls null), while $705$ km $\mathrm{Yb}^+$ exceeds $\mathrm{Sr}$ by $5\times$ in 2023 (ruling out a species-blind relativistic geopotential tide error) and the $835.5$ km link is null in 2022 despite more bins ($24$ days, $1{,}313$ bins: $8.6\times 10^{-18}, p_{\mathrm{WCB}} = 0.316$), marking the optical $M_2$ feature as campaign-specific and apparatus/species-selective rather than a replicated universal $\tilde g_{\mu\nu}$ lapse tide. Crucially, zero-fibre $705$ km anti-phase coherence between co-located $\mathrm{NPL\text{-}YbE3}/\mathrm{NPL\text{-}Sr1}$ and single-trap interleaved $\mathrm{PTB\text{-}Yb1E2}/\mathrm{PTB\text{-}Yb1E3}$ replicates out of sample from 2023 ($\mathrm{PA} = -0.292 \pm 0.104, p = 0.0052$, same-UTC-hour day-shuffle $p = 0.0090$ for $f \le 500\,\mu\text{Hz}$; $-0.335 \pm 0.091$, same-UTC-hour $p = 0.0025$ for $f \le 1{,}000\,\mu\text{Hz}$) to 2022 ($\mathrm{PA} = -0.239 \pm 0.099, p = 0.0163$, same-UTC-hour $p = 0.0355$; combined $n = 94$: parametric $z = -3.69, p = 2.27\times 10^{-4}$; $49{,}999$-draw pooled within-campaign same-UTC-slot permutation $p = 0.0010$; $22$-date sign-flip $p = 0.00198$; Cochran $p = 0.713$), whereas the separate-clock reference $\mathrm{PTB\text{-}Yb1E3}/\mathrm{PTB\text{-}Sr3}$ is null in both campaigns ($p = 0.616$ and $0.901$; full-sample $30$-UTC-date clustered apparatus contrast $\Delta\mathrm{PA} = -0.302 \pm 0.106$, $z_{\mathrm{cluster}} = -2.84, p = 0.0045$, 95% CI $[-0.513, -0.097]$, Welch $p = 0.0048$; simultaneous 5-clock matched-window subset $-0.365, p = 0.188$ across $8$ dates in 2023 and $-0.022, p = 0.813$ across $6$ dates in 2022). Target-blind 43-mode inversion in matched physical domains (Step 181e, accumulating integrated phase over the identical active support for both optical and GNSS clocks without artificial gap-edge cliffs or duplicated endpoint bins) localises single-trap $\mathrm{PTB\text{-}Yb1E2}/\mathrm{PTB\text{-}Yb1E3}$ across all four combinations of matched fractional frequency ($y_{\mathrm{GNSS}} = \Delta\delta t/\Delta t$: $989$ km, $p_{\mathrm{err}} = 0.0080$ ionofree; $994$ km, $p_{\mathrm{err}} = 0.0040$ precise) and matched integrated optical phase ($\delta t_{\mathrm{opt}} = \int y_{\mathrm{opt}}\,dt'$: $610$ km, $p_{\mathrm{err}} = 0.0120$, even/odd $1{,}029 / 1{,}514$ km ionofree; $665$ km, $p_{\mathrm{err}} = 0.0080$, even/odd $145 / 1{,}647$ km precise), localises co-located $\mathrm{PTB\text{-}Yb1E3}/\mathrm{PTB\text{-}Sr3}$ against the distant GNSS field across three of four matched cells ($1{,}066$ km, $p_{\mathrm{err}} = 0.0180$ precise frequency; $1{,}430$ km, $p_{\mathrm{err}} = 0.0399$ ionofree phase; $1{,}175$ km, $p_{\mathrm{err}} = 0.0200$ precise phase; $8{,}225$ km on first-differenced ionofree frequency), and localises $\mathrm{NPL\text{-}YbE3}/\mathrm{NPL\text{-}Sr1}$ to $324$ km ($p_{\mathrm{err}} = 0.0020, p_{\mathrm{score}} = 0.0359$) in matched ionofree frequency (noise-limited across the remaining three matched cells on its fragmented 19-day span; $0/200$ colored-noise surrogates on the original phase-domain benchmark, $p = 0.00498$).

Operationally, the frozen phase-resolved TEP clock prior requires no new hardware and under $1$ ms per epoch on existing CORS/RTK networks: it reduces sky-outage clock-residual error by $38.0\%$ at 1 h ($7.4$ ns) and $55.7\%$ at 8 h ($19.6$ ns, p99 $57.4$ ns inside ITU-T G.8272 PRTC-A $\pm 100$ ns), improves 90-day EUREF outage bridging by $14.8$–$44.5\%$ ($+2.8$–$17.3\%$ over distance-only TEP; beating all deployable baselines on held-out 2025 across three continents), restores $97.69\%$ $k = 3$ availability ($3.36$ m RMS with ANTEX calibration), improves carrier-phase 3-D RMSE by $+29.6\%$ and $k = 4$–$5$ 3-D RMS by $+14.5$–$48.0\%$ ($+15.1\%$ live NTRIP), and localises 43 live NTRIP stations to $214.7$ km median error ($191.8$ km enclosed). An archived, non-replayable October 2026 adaptive Rolling-Ridge Refit batch-reconstruction diagnostic is quarantined in Appendix A.21.

Keywords: Temporal Equivalence Principle; GNSS atomic clocks; Precise Point Positioning (PPP); spatial clock priors; GNSS outage bridging; timing holdover; cross-spectral phase alignment; optical clock networks

Current manuscript source: [00_abstract.html](site/components/00_abstract.html).

## Overview

TEP-PPP tests whether the spatial structure reported in GNSS receiver clocks can
be turned into a useful receiver-clock prior for GPS/GNSS positioning. The
repository contains the acquisition and processing code for the public
IGS/CODE/GFZ GNSS products (raw data is fetched by the `data`-tagged pipeline
steps and is not committed due to size), spatial-kernel code, falsification
controls, held-out benchmarks, position replays, the committed machine-readable
results they produced, and a machine-readable evidence ledger.

## Checking archived observatory scores

Run `python scripts/check_sealed_records.py` from the repository root. This uses only the three published JSON records. The live log and the later replay differ for 60 of 120 matched first windows. Their mean gains are +29.01% and +28.65%, respectively. Neither record establishes strict-future prediction. The original inputs, sealed weights and anchor log are unavailable for independent replay. See [Section 3.9](site/components/03_results.html) for the comparison and strict-future controls.

Step 180 records the original prospective protocol. Step 182 reconstructs weights from archived observations using a fresh temporary cache. It scores only epochs after both commitment and penalty selection, without completed-window centring. It stops on missing training data. Custom cutoffs are marked separately and the replay does not verify live envelopes. For lower-rate archives, set TEP_RIDGE_FIT_MIN_EPOCHS explicitly to match the sampling cadence and document that change.

## Key Findings

The current findings, numerical results and comparison assumptions are reported in [3. Results](site/components/03_results.html), [5. Conclusion](site/components/05_conclusion.html). The abstract above is synchronized from the current manuscript.

## The TEP Research Program

| Paper | Repository | Title | DOI |
|-------|-----------|-------|-----|
| **Paper 0** | [TEP](https://github.com/matthewsmawfield/TEP) | Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed | [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) |
| **Paper 1** | [TEP-GNSS](https://github.com/matthewsmawfield/TEP-GNSS) | Global Time Echoes: Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) |
| **Paper 2** | [TEP-GNSS-II](https://github.com/matthewsmawfield/TEP-GNSS-II) | Global Time Echoes: 25-Year Temporal Evolution | [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) |
| **Paper 3** | [TEP-GNSS-RINEX](https://github.com/matthewsmawfield/TEP-GNSS-RINEX) | Global Time Echoes: Raw RINEX Validation of Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) |
| **Paper 4** | [TEP-GL](https://github.com/matthewsmawfield/TEP-GL) | Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations | [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) |
| **Paper 5** | [TEP-GTE](https://github.com/matthewsmawfield/TEP-GTE) | Global Time Echoes: Empirical Validation of the Temporal Equivalence Principle | [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) |
| **Paper 6** | [TEP-UCD](https://github.com/matthewsmawfield/TEP-UCD) | Universal Critical Density: Unifying Atomic, Galactic, and Compact Object Scales | [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) |
| **Paper 7** | [TEP-RBH](https://github.com/matthewsmawfield/TEP-RBH) | The Soliton Wake: A Runaway Black Hole as a Gravitational Soliton | [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) |
| **Paper 8** | [TEP-SLR](https://github.com/matthewsmawfield/TEP-SLR) | Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging | [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) |
| **Paper 9** | [TEP-EXP](https://github.com/matthewsmawfield/TEP-EXP) | What Do Precision Tests of General Relativity Actually Measure? | [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) |
| **Paper 10** | [TEP-COS](https://github.com/matthewsmawfield/TEP-COS) | Suppressed Density Scaling in Globular Cluster Pulsars | [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) |
| **Paper 11** | [TEP-H0](https://github.com/matthewsmawfield/TEP-H0) | The Cepheid Bias: Resolving the Hubble Tension | [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) |
| **Paper 12** | [TEP-JWST](https://github.com/matthewsmawfield/TEP-JWST) | A Unified Resolution to the JWST High-Redshift Anomalies | [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) |
| **Paper 13** | [TEP-WB](https://github.com/matthewsmawfield/TEP-WB) | Temporal Shear Recovery in Gaia DR3 Wide Binaries | [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) |
| **Paper 14** | [TEP-GNSS-MGEX](https://github.com/matthewsmawfield/TEP-GNSS-MGEX) | MGEX Multi-GNSS Clock Replication | [10.5281/zenodo.20572726](https://doi.org/10.5281/zenodo.20572726) |
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Clock-Sector Response in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
| **Paper 16** | [TEP-J0437](https://github.com/matthewsmawfield/TEP-J0437) | Synchronization Holonomy in Pulsar Scintillation | [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619) |
| **Paper 17** | [TEP-LLR](https://github.com/matthewsmawfield/TEP-LLR) | Lunar Laser Ranging and the Nordtvedt Effect | [10.5281/zenodo.19446028](https://doi.org/10.5281/zenodo.19446028) |
| **Paper 18** | [TEP-HC](https://github.com/matthewsmawfield/TEP-HC) | EFT Mapping and Acoustic Peak Constraints via hi_class | [10.5281/zenodo.20572722](https://doi.org/10.5281/zenodo.20572722) |
| **Paper 19** | [TEP-LENS](https://github.com/matthewsmawfield/TEP-LENS) | Blind-Prediction Residual Test in Multiply-Imaged Supernovae | [10.5281/zenodo.20572724](https://doi.org/10.5281/zenodo.20572724) |
| **Paper 26** | [TEP-C0](https://github.com/matthewsmawfield/TEP-C0) | A Covariant Alternative to Cosmic Expansion | [10.5281/zenodo.20370143](https://doi.org/10.5281/zenodo.20370143) |
| **Paper 28** | [TEP-BH](https://github.com/matthewsmawfield/TEP-BH) | Black Holes and the Temporal Horizon | [10.5281/zenodo.21677826](https://doi.org/10.5281/zenodo.21677826) |
| **Paper 33** | **TEP-PPP** (This repo) | Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging | [10.5281/zenodo.23704945](https://doi.org/10.5281/zenodo.23704945) |

## Evidence Pipeline

| Stage | Purpose | Primary artifacts |
|---|---|---|
| T1–T5 & phase scale | global structure, phase-cos $\lambda_T$, and satellite CSD | `step_10`–`step_16`, `step_36_meo_csd.json`, `step_53_coherent_lambda.json` |
| Nested CV & LODO | held-out clock prediction and conventional battery | `step_25_kernel_selection.json`, `step_34_heldout_lodo.json`, `step_38_baseline_battery.json` |
| Causal outage & holdover | dense-network bridging, phase Gram, and TCXO/OCXO/Rb benchmark | `step_55_dense_outage_prediction.json`, `step_56_phase_predictive_bridge.json`, `step_60_operational_benefits.json` |
| Out-of-year & multi-region | frozen 2024→2025 LF+MF Gram, 3-band $\lambda$ on COD+GFZ, 30/30 seasonal sweep | `step_96_leftover_clock_supremacy.json`, `step_104b_seasonal_regional_sweep.json`, `step_140_multiband_controls.json`, `step_153_cross_product.json` |
| Degraded-sky positioning | $k=3$ blind solve, $k=4$ PRIDE-PPP-AR (P3), $k=4\text{–}5$ SPP flagship | `step_48_three_satellite.json`, `step_62_ppp_degraded.json`, `step_106_degraded_sky_position_flagship.json` |
| Oscillator screening & tides | quartz/atomic decomposition, co-located anchors, $M_2/S_2$ phase, blind localisation | `step_65c_oscillator_noise_null.json`, `step_77_colocated_screening_differential.json`, `step_80_clock_field_localisation.json`, `step_164`–`step_171` |
| Live NTRIP & 68-station RRR | 10-station blind live replication (P4) and continuous walk-forward observatory | `step_37b_ntrip_process.json`, `live_rrr_attribution_and_position.json`, `step_168_live_network_tep_evidence.json`, `step_170_clock_field_localisation_live.json` |
| Gate ledger | claim/evidence consistency | `evidence_audit.json`, `EVIDENCE_STATUS.md` |

## Repository Structure

```text
TEP-PPP/
├── core/                    # Canonical TEP and PPP kernels
├── rpi/                     # Live GNSS Skill Observatory server, 1 Hz EKF, RRR, and PPP-AR engine
├── scripts/
│   ├── lib/                 # Shared data, kernel, NTRIP/OS Net clients, and estimator code
│   ├── live/                # Real-time 68-station NTRIP kriging server, product fetcher, and capture tools
│   └── steps/               # Numbered experiments and controls (step_01 .. step_181d)
├── tests/                   # Validity and live-engine regression tests (202 tests)
├── data/                    # GNSS inputs and deterministic caches (not versioned)
├── results/
│   ├── outputs/             # Machine-readable experiment results
│   └── figures/             # Generated figures
├── logs/                    # Per-step execution logs
├── site/                    # Manuscript website source (components/ -> dist/)
├── README.md
├── CITATION.cff
├── CITATION.bib
├── VERSION.json
├── version.txt
├── zenodo.txt
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/matthewsmawfield/TEP-PPP.git
cd TEP-PPP
python -m pip install -r requirements-lock.txt
```

## Reproduction Pipeline

### Step 48 replay

The archived one-hour phase result (5.76 m vs 5.53 m for AR(1)) uses interpolated reference clocks and inferred steering. The separate [past-only replay](results/outputs/step_48_position_replay_1h.json) uses a smaller available sample and the current kernel. On 12,853 common fixes, phase TEP gives 4.28 m 3-D RMS versus 3.98 m for AR(1) and 4.12 m for persistence. Availability is 97.69%. The P2 superiority criterion remains unmet.

The v0.1 lock file above pins older packages. Use a separate environment with the local 2024 observations and products to reproduce the one-hour experiment using Python 3.14.7, NumPy 2.5.5 and SciPy 1.18.1. The historical NumPy 2.1.3 installation on this Python build showed unintended array mutation on long series.

    TEP_STEP48_K=3 TEP_STEP48_WINDOWS=3600 TEP_STEP48_BASIN=1 TEP_STEP48_WORKERS=6 TEP_STEP48_OUTPUT=step_48_position_replay_1h.json python scripts/steps/step_48_three_satellite.py

The historical table is protected. Clock-only runs default to a separate file. The December clock-only experiment is preserved in [its original form](results/outputs/step_48_clock_only_20261219.json). Its blind-solve flag is stale and the positioning table is empty.

### Steps 55 and 56

The full 2024 replays cover 90 and 45 days respectively. With the verified archive in the sibling `TEP-GNSS-RINEX/data/processed` directory, prepare the supplemental links and enable them for these two runs. Local dense files take precedence. The scripts write to the release output paths.

    python scripts/diag/prepare_dense_replay.py
    TEP_DENSE_SUPPLEMENT=data/replay2024 python scripts/steps/step_55_dense_outage_prediction.py
    TEP_DENSE_SUPPLEMENT=data/replay2024 python scripts/steps/step_56_phase_predictive_bridge.py

### Other analyses

Python 3.10+ is required. Verify committed artifacts or rerun the pipeline:

```bash
# Fast code/result/manuscript consistency check
python scripts/reproduce.py --verify-only

# List the real pipeline step names
python scripts/run_pipeline.py --list

# Reuse local data and run the complete analysis
python scripts/run_pipeline.py --skip-data

# Fast subset (skips network and heavy steps)
python scripts/run_pipeline.py --quick --skip-data

# Resume or run one step
python scripts/run_pipeline.py --from-step step_25_kernel_selection --skip-data
python scripts/run_pipeline.py --only-step step_38_baseline_battery --skip-data

# Run tests and byte-compile check
python -m pytest -q
python -m compileall -q core scripts tests

# Build manuscript from HTML components (static site + markdown)
cd site && npm ci && npm run build
```

## Citation

```bibtex
@article{smawfield2026tepppp,
  title={Temporal Equivalence Principle: Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging},
  author={Smawfield, Matthew Lukin},
  journal={Zenodo},
  year={2027},
  doi={10.5281/zenodo.23704945},
  url={https://doi.org/10.5281/zenodo.23704945},
  note={Preprint v0.10 (Pune)}
}
```

See [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib).

## License

Creative Commons Attribution 4.0 International (CC-BY-4.0); see [LICENSE](LICENSE).

## Open Science Statement

This is an open research preprint repository. Manuscript sources, pipeline code, and derived outputs are provided to support transparent inspection and independent reproduction. Feedback and collaboration are warmly invited.

## Contact

**Email:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
