# Temporal Equivalence Principle: Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23704945.svg)](https://doi.org/10.5281/zenodo.23704945)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![Temporal Equivalence Principle: Phase-Resolved Spatial Clock Priors for GNSS Outage Bridging](site/public/image.webp)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.8 (Pune)

**First published:** 29 October 2026 · **Last updated:** 22 December 2026
**Status:** Preprint  
**DOI:** [10.5281/zenodo.23704945](https://doi.org/10.5281/zenodo.23704945)  
**Website:** [https://mlsmawfield.com/tep/ppp/](https://mlsmawfield.com/tep/ppp/)  
**Paper Series:** TEP Series · Group B (II. Global Time Echoes: GNSS Atomic Clock Networks) · Paper 33 (`B33`)

## Abstract

<!-- Generated from site/components/00_abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

The Temporal Equivalence Principle (TEP) predicts that proper time behaves as a dynamical scalar field, producing spatially correlated fluctuations in distributed clock networks. Papers 1–3 established persistent, distance-structured clock correlations across 364–539 GNSS stations and up to 1.17 billion station-pair measurements, identifying a structured multi-thousand-kilometre spatial covariance scale in receiver clock residuals. This scale is band- and product-conditioned (with the pooled precise-clock family near $\lambda_T \approx 4{,}200$ km) and is not itself a scalar Compton wavelength. This study extends the detection onto satellite-pair geometries that share no receiver/common-view geometry and onto independently acquired optical-clock data, separates the signal from its leading geodetic and instrumental confounds, and converts the spatial covariance into a deployment-ready navigation and timing prior. Independent measurement geometry or data acquisition is distinguished throughout from independent analysis or theoretical replication.

In the cross-spectral phase-alignment observable $\cos(\arg \sum_f S_{ij}(f))$, precise receiver clocks recover $\lambda = 4{,}348$ km on COD and $4{,}076$ km on GFZ ($R² = 0.898$ and $0.955$, $25$–$27\sigma$ above phase-randomised nulls), while orbiting satellite clock pairs — sharing no ground receiver and no common-view geometry — exhibit distance-structured phase alignment at $10.6$–$15.9\sigma$ and $26.4\sigma$ on a GPS×Galileo cross-constellation arm ($\lambda = 8{,}140 \pm 795$ km, a band-membership statement within a shared analysis-centre adjustment rather than an independent recovery of the ground scale). On the ground, two-stage panel regression separates the zero-shared-satellite intercept from co-visibility ($\mathrm{PC} = -0.164$ at $10.8\sigma$, strengthening to $-0.267$ with solar-time control), preserves the $500$–$800$ km East–West anisotropy ($+0.130 \rightarrow +0.126$), and ranks the Cosmic Microwave Background dipole first among the tested celestial axes under sub-diurnal Earth-rotation aperture synthesis (winning $300/300$ day-clustered bootstrap draws), although a phase-fitted solar-time template scores higher in both held-out half-year comparisons. Oscillator-class stratification shows that idiosyncratic noise is nearly identical between quartz and atomic stations ($1.01\times$) whereas network-coupled coherent low-frequency RMS amplitude is $2.99\times$ larger on quartz, increasing to $7.36\times$ in the station-median comparison ($p = 0.0278$). The lunar $M_2$ tidal phase couples to metadata-verified quartz clocks (dependence-preserving joint COD+GFZ station-permutation $z_{\mathrm{joint}} = +5.73\sigma, p_{\mathrm{joint}} = 0.0003$, conditional Fisher $p_{\mathrm{perm}} = 1.9\times 10^{-6}$, vs atomic $z_{\mathrm{joint}} = -0.87\sigma, p_{\mathrm{joint}} = 0.374$, Fisher $0.55$). The two clock classes probe different physical processes, bulk acoustic shear in piezoelectric quartz and localized hyperfine transitions in atoms.

The per-station broadband-coupling decomposition is statistically inconclusive at $n = 25$ (raw $\eta²$ favours the many-category antenna factor only through the degrees-of-freedom bias of unadjusted variance ratios; after correction the antenna factor is indistinguishable from chance with partial $\omega² < 0$ while oscillator class carries the only positive effect size). The oscillator-class signature is retained at lunar $M_2$ and in the co-located differentials.

A same-programme reanalysis of independently acquired data from the 65-day 2023 European optical-fibre clock campaign across NPL, LNE-OP/SYRTE, PTB, and INRIM constrains differential frequency-ratio offsets across the Doppler-cancelled NPL–PTB link to $-7.1 \pm 7.7\times 10^{-18}$ ($1\sigma$; conditional $95\%$ single-effect envelope $\le 2.2\times 10^{-17}$, with $1$ s 3-node star-tree closure at $-4.39\times 10^{-20}$ on the $b_1 = 0$ tree). Remote links show an excess sub-mHz floor of $\tau_{\mathrm{DL}} = 8.68$–$27.92\times 10^{-18}$ (co-located floor $0.00\times 10^{-18}$ at NPL vs $7.86$ and $24.76\times 10^{-18}$ at PTB, consistent with universal $\tilde g_{\mu\nu}$ coupling for co-located atomic transitions; 4-clock baseline excess $7.63$–$7.74\times 10^{-18}$ on $212{,}605$ simultaneous $1$ s common epochs and $7.30\times 10^{-18}$ full-campaign; 8-pair $\rho = +0.927, p = 9.4\times 10^{-4}$, 4-group $\rho_{\mathrm{group}} = +0.800$, exact one-sided $p = 0.167$). The $705$ km comparison also shows enhanced lunar $M_2$ amplitude (Fisher $p = 0.0014$ raw, $0.0019$ demeaned; joint $\mathrm{Yb^+\,E3}-\mathrm{Sr}$ simultaneous phase clustering $R = 0.990, p_{\mathrm{joint,6h}} = 0.0230$ vs $R = 0.477$ for four geographic ratios on a separate window ($R = 0.358$ for the same three simultaneous ratios)). The analysis detects zero-fibre $705$ km anti-phase apparatus/trap gradient coherence between co-located optical pairs at NPL and PTB ($\mathrm{PA} = -0.335 \pm 0.091, z = -3.69, z_{\mathrm{null}} = -3.27, p_{\mathrm{perm}} = 0.0010$). It localises the zero-satellite optical clock pairs globally to $879$–$1{,}416$ km against the 366-station GNSS archive (conditional two-site Fisher $p = 0.0030$; shared GNSS reference; sub-diurnal $f > 30\,\mu\text{Hz}$ error $704$–$1{,}285$ km).

The phase-resolved TEP clock prior (frozen from the preceding 24 h) requires no new hardware and under 1 ms per epoch on existing CORS/RTK networks: (i) for timing holdover, it reduces sky-outage clock-residual error by $38.0\%$ at 1 h ($7.4$ ns) and $55.7\%$ at 8 h ($19.6$ ns, p99 $57.4$ ns inside the ITU-T G.8272 PRTC-A $\pm 100$ ns envelope out to 8 h), falling below nominal datasheet drift specifications of a $\sim\$300$ OCXO from 10 min onward and a $\sim\$2{,}000$ Rubidium standard from 30 min onward ($6.6$ ns vs $9.1$ ns at 30 min; network-assisted residuals versus manufacturer datasheets, pending controlled hardware testing); (ii) for outage bridging, the fixed distance kernel reduces clock RMS by $14.8$–$44.5\%$ ($24.3$–$44.0\%$ versus persistence) over 90 EUREF days while the phase-resolved prior adds a further $2.8$–$17.3\%$ over distance-only TEP ($4.9$–$23.7\%$ over causally cross-validated conventional spatial prediction across 30 min–8 h) and beats every deployable baseline on held-out 2025 across Europe, North America, and East Asia; and (iii) for degraded-geometry positioning, it restores $k = 3$ availability in single-epoch code SPP (one-hour replay on 70 station-days with past-only clock inputs, $97.69\%$ availability and $4.28$ m RMS vs $3.98$ m for AR(1) under crossed clock estimators, narrowing to $3.85$–$4.01$ m under matched SPP clock estimators and $3.36$ m vs $3.35$ m with ANTEX phase-centre calibration and causally gated innovation kriging), yields a $+29.6\%$ 3-D carrier-phase RMSE reduction, improves $k = 4$–$5$ 3-D RMS by $+14.5$–$48.0\%$ ($+15.1\%$ on a 9.5 h blind live NTRIP capture), and localises co-located GNSS anchors to $339$ km (Matera) and $744$ km (Tahiti) and 43 live NTRIP stations to $214.7$ km median error ($191.8$ km on enclosed stations). Much of the incremental spatial predictive performance is carried by the empirical cross-spectral phase structure, while physical identification of the underlying TEP field rests on the joint multi-channel spatial, oscillator-class, satellite-pair, and optical-clock tests.

As a separate completed-window batch spatial-reconstruction diagnostic (§3.9), Rolling-Ridge Refit across a 68-station live observatory achieves $+2.75\%$ tapered / $+3.39\%$ untapered clean-origin fit-half transfer ($z = +5.8$ to $+6.6$ above station permutation; $-0.68\%$ on strictly future zero-overlap slices and $-2.09\%$ across the $7{,}140$-pair strict-future lattice, vs $+29.01\%\text{–}35.84\%$ under completed-window overlapping batch retrodiction; strictly trailing-only per-epoch operators are enforced for prospective runs). For this experiment the release contains archived scores and summary statistics. On the same 120 first windows, the live log and later replay give mean gains of $+29.01\%$ and $+28.65\%$, respectively. The original observations and sealed weights are unavailable for independent replay.

Keywords: Temporal Equivalence Principle; GNSS atomic clocks; Precise Point Positioning (PPP); spatial clock priors; GNSS outage bridging; timing holdover; cross-spectral phase alignment; cryptographically sealed evaluation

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
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Temporal Shear in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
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
│   └── steps/               # Numbered experiments and controls (step_01 .. step_180)
├── tests/                   # Validity and live-engine regression tests (157 tests)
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
  year={2026},
  doi={10.5281/zenodo.23704945},
  url={https://doi.org/10.5281/zenodo.23704945},
  note={Preprint v0.8 (Pune)}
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
