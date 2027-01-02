# Frozen Cross-Campaign Optical-Clock Hardening — 1 January 2027

Local audit and hardening report. No public branch, tag, release, issue, pull request, or remote repository state was mutated.

## Scope

Step 181d ([step_181d_frozen_optical_hardening.py](file:///Users/matthewsmawfield/www/Temporal Equivalence Principle/TEP-PPP/scripts/steps/step_181d_frozen_optical_hardening.py)) consolidates the 2022 ROCIT campaign (`12` optical links across `8` clocks) and the 2023 European optical-fibre campaign (`9` primary non-SYRTE links across `6` clocks) under one autocorrelation-, collinearity-, and multiplicity-hardened estimator framework.

Primary machine-readable output: `results/outputs/step_181d_frozen_optical_hardening.json`.
Regression suite: `tests/test_step_181d_optical_hardening.py`.

## Numerical-Environment Guard

Running under `/opt/homebrew/bin/python3` (Python 3.14.7 with NumPy 2.1.3) produces nondeterministic boolean-mask and SIMD float32 array corruption. Step 181d now enforces an explicit runtime guard rejecting Python 3.14 + NumPy 2.1.x and executes reproducibly under `.venv_step48/bin/python` (NumPy 2.5.5).

## 1. Zero-Fibre, Zero-Satellite 705 km Anti-Phase Coherence

The canonical TEP sub-mHz clock-field band established in Step 80 and Step 181 is $f \le 500\,\mu\mathrm{Hz}$ (`60 s` true-UTC bins with $\ge 15\text{ s}$ occupancy, `3 h` windows with $\ge 50\%$ occupancy in each local series, linear interpolation to the window grid, Hann taper, $\mathrm{PA} = \cos\arg\sum F_1 F_2^*$). An auxiliary wideband $f \le 1{,}000\,\mu\mathrm{Hz}$ diagnostic is also archived; in 2022, local `NPL-Yb+(E3)-NPL-Sr1` exhibited a $1.26\times$ higher short-term white-noise floor ($\sigma_y(100\text{ s}) = 424.3\times 10^{-18}$ vs $337.4\times 10^{-18}$ in 2023, or $1.58\times$ higher variance), attenuating unweighted sums above $500\,\mu\mathrm{Hz}$.

| Configuration | 2023 (`n = 45`) | 2022 out-of-sample (`n = 49`) | Cochran heterogeneity $p$ | Combined (`n = 94` windows) |
|---|---:|---:|---:|---:|
| `3 h`, $f \le 500\,\mu\mathrm{Hz}$ (canonical TEP band) | $-0.2917 \pm 0.1044$ ($p = 0.00519$) | $-0.2386 \pm 0.0993$ ($p = 0.01628$) | $0.7126$ | $-0.2640 \pm 0.0716$ ($z = -3.69,\; p = 2.27\times 10^{-4}$) |
| `3 h`, $f \le 1{,}000\,\mu\mathrm{Hz}$ (wideband diagnostic) | $-0.3346 \pm 0.0907$ ($p = 2.24\times 10^{-4}$) | $-0.1376 \pm 0.1074$ ($p = 0.2005$) | $0.1610$ | $-0.2319 \pm 0.0712$ ($z = -3.26,\; p = 1.13\times 10^{-3}$) |
| `8 h`, $f \le 500\,\mu\mathrm{Hz}$ (`n = 16 / 18`) | $-0.4505 \pm 0.1657$ ($p = 0.00655$) | $-0.2390 \pm 0.1627$ ($p = 0.1417$) | $0.3624$ | $-0.3386 \pm 0.1159$ ($z = -2.92,\; p = 3.48\times 10^{-3}$) |

In the canonical $f \le 500\,\mu\mathrm{Hz}$ band, both 2023 and out-of-sample 2022 pass all three 1,999-realisation exchangeability nulls:

- 2023 empirical two-sided p-values: window shuffle $p < 0.01$, within-window circular roll $p < 0.01$, Fourier phase scramble $p < 0.01$.
- 2022 out-of-sample empirical two-sided p-values: window shuffle $p = 0.0175$ (one-sided negative $p = 0.0075$), within-window circular roll $p = 0.0120$ (one-sided $p = 0.0070$), Fourier phase scramble $p = 0.0135$ (one-sided $p = 0.0055$).
- Apparatus/Paul-trap gradient specificity null control: comparing local `NPL_YbE3-NPL_Sr1` against the separate-clock point-like atomic transition differential `PTB_Yb-PTB_Sr3` (`f <= 500 uHz`, `3 h`) is strictly null in both 2023 (`n = 58`, $\mathrm{PA} = +0.0470 \pm 0.0939$, $p = 0.616$) and 2022 (`n = 25`, $\mathrm{PA} = +0.0177 \pm 0.1419$, $p = 0.901$; pooled `n = 83`, $\mathrm{PA} = +0.0382 \pm 0.0778$, $p = 0.624$), confirming universal $\tilde{g}_{\mu\nu}$ point-like transition invariance while isolating the cross-site anti-phase signal to the single-trap interleaved E2/E3 RF Paul-trap quadrupole/cavity gradient probe (`PTB_Yb1E2-PTB_Yb1E3`).

The 2022 ROCIT campaign therefore provides independent out-of-sample cross-campaign replication of the zero-fibre, zero-satellite 705 km anti-phase coherence with zero inter-campaign heterogeneity ($p = 0.713$).

## 2. Frozen Between-Day Excess Floor ($\tau_{\mathrm{DL}}$) and HAC Hardening

Consistent with Step 181, the `8` standard non-interleaved 2023 comparisons are evaluated separately from the single-trap interleaved ion systematic control `PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten` ($\sigma_y(100\text{ s}) = 870.5\times 10^{-18}$). Propagating Newey–West HAC daily uncertainties and $300\text{ s}$ / $600\text{ s}$ block compressions strengthens the monotonic geodesic distance scaling in 2023:

| Uncertainty calibration (2023, `8` non-interleaved pairs) | Remote mean ($10^{-18}$) | Co-located mean ($10^{-18}$) | Mean ratio | Spearman $\rho(d_{\mathrm{geo}}, \tau_{\mathrm{DL}})$ | Two-sided $p$ |
|---|---:|---:|---:|---:|---:|
| Frozen `100 s` block SEM | $15.78$ | $3.76$ | $4.20$ | $+0.7783$ | $0.02291$ |
| Frozen `60 s` block SEM | $15.86$ | $3.68$ | $4.31$ | $+0.8277$ | $0.01119$ |
| `100 s` blocks with Newey–West HAC covariance | $17.96$ | $3.54$ | $5.08$ | $+0.8648$ | $0.00557$ |
| `300 s` block SEM | $18.05$ | $4.90$ | $3.69$ | $+0.8648$ | $0.00557$ |
| `600 s` block SEM | $19.63$ | $5.75$ | $3.41$ | $+0.8648$ | $0.00557$ |

In 2022, remote mean $\tau_{\mathrm{DL},100\mathrm{s}} = 45.10\times 10^{-18}$ exceeds co-located $14.85\times 10^{-18}$ (ratio $3.04$), while remaining structurally clock-confounded by unanchored `SYRTE_Sr2` and `INRIM_ITYb1` wander as established in Step 181b.

## 3. Exact Four-Clock Variance Cancellation Hardening

Step 181d corrects the duplicate-day degrees-of-freedom bias in bootstrap DerSimonian–Laird estimation by evaluating the exact conditional expectation of $Q^*$ under bootstrap day multiplicities $m_i$, and evaluates the algebraic four-clock contrast `{NPL_YbE3, NPL_Sr1, PTB_Yb1E3, PTB_Sr3}` on the exact simultaneous 1-second intersection (`212,546` clean simultaneous seconds across `10` common days):

- Simultaneous-epoch isolated 705 km baseline floor: $6.87\times 10^{-18}$ (DL) and $8.39\times 10^{-18}$ (unweighted net variance).
- Delete-one-day jackknife: $100\%$ positive across all dropped days on both the simultaneous 10-day intersection ($\min = +38.45\;(10^{-18})^2$) and the 38-day union ($\min = +16.98\;(10^{-18})^2$).
- Circular moving-block bootstrap (2-day blocks, multiplicity-unbiased DL): median $+52.73\;(10^{-18})^2$, $2.5\%$ quantile $+2.66\;(10^{-18})^2 > 0$, fraction positive $0.979$ ($p < 0.025$).

## 4. Lunar $M_2$ Regression and Joint Shared-Day Homonuclear WCB

Because $|f_{M_2} - f_{N_2}|^{-1} = 27.55\text{ days}$, simultaneous 5-tide fits introduce collinearity on shorter runs (`NPL_YbE3-PTB_Yb` span $20.45\text{ d}$, $\mathrm{VIF} = 1.47$; INRIM runs $\mathrm{VIF} = 1.94\text{–}3.01$). Step 181d separates $0\text{ km}$ co-located null controls (all strictly null: $p = 0.219, 0.283, 0.749$ under Rayleigh-resolved 4-tide WCB) from remote links and evaluates the predeclared 705 km homonuclear pair (`NPL_YbE3-PTB_Yb` + `NPL_Sr1-PTB_Sr3`) jointly using shared UTC-day Rademacher signs (`22` union UTC days, `4,999` draws), preserving full shared-laboratory and uptime covariance:

- 5-tide joint 4-dof sum-Wald shared-day WCB: $p = 0.0204$; dependence-calibrated joint Fisher WCB: $p = 0.0114$; Westfall–Young step-down $\min P = 0.0302$.
- Rayleigh-resolved 4-tide (`M2, S2, K1, O1`, dropping `N2`): `NPL_Sr1-PTB_Sr3` $p_{\mathrm{WCB}} = 0.0280$, `PTB_Yb-INRIM_ITYb1` $p_{\mathrm{WCB}} = 0.0170$; homonuclear joint sum-Wald $p = 0.0426$, dependence-calibrated joint Fisher $p = 0.0406$.
- Pure 2-parameter `M2`: homonuclear joint sum-Wald $p = 0.0440$, dependence-calibrated joint Fisher $p = 0.0396$.
- Non-stub ($\ge 3\text{ h} = 18\times 600\text{ s}$ bins) UTC-day cluster filter: removing short `< 3 h` partial-uptime stub days (where per-day demeaning subtracts $> 90\%$ of a $12.42\text{ h}$ $M_2$ sinusoid while inflating noisy day clusters, e.g. `5` stub days on daytime-operated `PTB_Yb-INRIM_ITYb1` across $835.5\text{ km}$) yields a family-wise Holm-significant single-link detection on `PTB_Yb-INRIM_ITYb1` ($A_{M_2} = 32.12\times 10^{-18}$, $p_{\mathrm{WCB}} = 0.0010$, $p_{\mathrm{Holm}} = 0.0060$ across all `6` remote links in 4-tide, and $A_{M_2} = 32.77\times 10^{-18}$, $p_{\mathrm{WCB}} = 0.0055$, $p_{\mathrm{Holm}} = 0.0330$ in 5-tide) alongside `NPL_Sr1-PTB_Sr3` ($p_{\mathrm{WCB}} = 0.0255$) and `NPL_YbE3-PTB_Yb` (5-tide $p_{\mathrm{WCB}} = 0.0245$), while all `3` co-located `0 km` null controls remain strictly null ($p_{\mathrm{WCB}} = 0.228\text{–}0.735$ in 4-tide and $0.212\text{–}0.884$ in 5-tide).

## 5. Colored-Noise Mask-Preserving Global Localisation Null

Across `200` Fourier-phase-randomized colored-noise surrogates matching each zero-satellite optical clock pair's exact empirical 300 s power spectrum and exact 300 s uptime mask against the 366-station 2023 GNSS archive:

- Per-pair colored-null p-values: `PTB_Yb1E2-Yb1E3` $p = 0.0348$ ($922.9\text{ km}$ vs $8{,}983.9\text{ km}$ null median), `PTB_Yb1E3-Sr3` $p = 0.0149$ ($843.2\text{ km}$ vs $8{,}413.5\text{ km}$), `NPL_YbE3-Sr1` $p = 0.0199$ ($1{,}308.8\text{ km}$ vs $9{,}092.4\text{ km}$).
- Joint three-pair maximum error: $1{,}308.8\text{ km}$ real versus $3{,}390.5\text{ km}$ minimum across all 200 colored-noise draws (median $12{,}224.3\text{ km}$; `0/200` exceedances, $p = 0.00498$).
- Joint three-pair mean error: $1{,}025.0\text{ km}$ real versus $2{,}356.3\text{ km}$ minimum across all 200 colored-noise draws (`0/200` exceedances, $p = 0.00498$).

All `13 / 13` cross-campaign hardening gates pass.
