# Corrected positioning and clock replays · 22 December 2026

> **Historical Step 48 analysis.** The positioning results below precede the WGS84 and satellite-selection fixes. The [current one-hour replay](outputs/step_48_position_replay_1h.json) gives 4.28 m for phase TEP, 3.98 m for AR(1) and 4.12 m for persistence across 12,853 common fixes. See the [current replay commands](../README.md#step-48-replay).

The corrected one-hour phase prior gave **4.256 m 3D RMS** against **3.954 m for AR(1)** and **4.095 m for persistence**. Reversing the legacy clock scale error accounts for roughly 85% of the original gap to AR(1). The remaining loss is largely explained by applying a correction learned on one clock estimator to a different estimator. The blind positioning criterion remains unmet.

## Primary Step 48 result

The full run covers 70 station-days on 2024 days 100–106, all five satellite counts (3, 4, 5, 6 and 8), and three window lengths. These rows use the blind nonlinear phase arm tep_blind_phase_s56. The JSON headline describes the separate integrity arm. The table uses the phase arm that determines the positioning gate.

| Outage window | Common 3-satellite fixes | AR(1) | Persistence | Phase TEP |
|---|---:|---:|---:|---:|
| 10 minutes | 2,195 | 5.337 | 5.493 | 5.522 |
| 1 hour | 12,730 | 3.954 | 4.095 | 4.256 |
| 4 hours | 54,525 | 7.400 | 7.663 | 7.891 |

For one hour, availability was 97.46%. The phase arm lost on daily RMS to both controls on all seven days. It won 37.8% of individual fixes against AR(1). The relative RMS excess was 7.64% versus AR(1) and 3.93% versus persistence. Paired resampling of complete days gave descriptive 95% intervals of 3.94–13.15% and 2.64–5.04%, respectively. Only seven day clusters are available. The two starting times have different satellite geometry, and longer runs include different epochs, so comparisons of RMS across rows are not pure horizon effects.

The previous replay gave 6.023 m. The corrected held-sample control gives 4.269 m and prorating the first observed interval gives 4.256 m. The cadence change has a small effect at one hour. Its effect varies by horizon. At four hours the held control gives 7.823 m.

Across all 13,062 one-hour clock attempts the correction had 1.115 m RMS and correlation −0.044 with the change needed to cancel persistence error. Its squared contribution added 1.242 m² and the cross term added another 0.410 m². The forecast therefore increased clock RMS from 1.642 to 2.085 m before the blind position solve. AR(1) gave 1.399 m. The historical calibration blend applied to AR(1) yielded 3.952 m 3D RMS, only 0.002 m better than AR(1). Its network weight was zero 73.6% of the time and averaged 1.82%. This is effectively temporal performance.

## Files

- [Full Step 48 replay](outputs/step_48_position_replay_corrected.json) and [matched audit](outputs/step_48_paired_audit.json)
- [Step 55](outputs/step_55_dense_outage_prediction_corrected.json) and [Step 56](outputs/step_56_phase_predictive_bridge_corrected.json)
- [Estimator refits](outputs/step_48_clock_observable.json) and [crossed clock products](outputs/step_48_clock_transfer.json)
- [Joint wet-delay fits](outputs/step_48_spp_replay.json) and [fixed wet-delay fits](outputs/step_48_spp_fixed_wet.json)

## Why the clock result changes between experiments

Step 48 uses a local trend fitted over 30 minutes. Its persistence control carries the last clock residual forward on that trend. AR(1) relaxes the residual toward its recent mean. The phase prior adds the estimated change of the network clocks to persistence. A one-hour Step 48 result pools forecasts throughout each outage. Steps 55 and 56 instead score a single endpoint at the specified horizon, fit two-hour histories, and predict the detrended residual level. Both sides of those clock tests use the same archived product.

| One-hour clock endpoint | Days | Epochs | Persistence | AR(1) | Distance TEP | Phase TEP |
|---|---:|---:|---:|---:|---:|---:|
| Step 55 | 90 | 181,222 | 3.690 | 3.691 | 2.480 | — |
| Step 56 | 45 | 43,920 | 3.419 | 3.596 | 2.344 | 2.226 |

All errors are RMS metres. Each sample contains distinct 2024 development dates. Step 55 has a much smaller advantage over conventional spatial methods. At one hour inverse distance weighting gives 2.493 m. In Step 56 the distance kernel gives 2.344 m, the simple network mean 2.438 m and the phase-only control 2.230 m. These results establish predictability within this archive. They do not identify the physical source of the shared component.

### Changing only the estimator

The archive uses RTKLIB single-point positioning with precise orbits, a modelled troposphere and a 15° elevation mask. The Step 48 full-sky clock proxy fixes the surveyed receiver coordinates and fits clock plus zenith wet delay from observations above 10°. Even when both clock series have correct units, the estimates distribute errors differently.

I refitted the Step 48 observations and compared 19,600 matched five-minute increments across all 70 station-days. The independent least-squares refit reproduced the Step 48 clock changes within 6 × 10⁻¹² m.

| Fit on the same prefit observations | Correlation with archive changes | Spearman rank correlation |
|---|---:|---:|
| Surveyed XYZ, estimate clock and wet delay | −0.506 | −0.444 |
| Surveyed XYZ, estimate clock alone | +0.241 | +0.258 |
| Estimate XYZ and clock, 10° mask | +0.782 | +0.803 |
| Estimate XYZ and clock, 15° mask | +0.901 | +0.900 |

The last fit approximates key settings of the archive producer. It does not reproduce its whole pipeline. The Step 48 clock and fitted wet-delay changes have rank correlation −0.871. This helps explain why transferring a correction across these estimators can point in the wrong direction. The archive exporter configuration is in the sibling TEP-GNSS-RINEX project at scripts/steps/step_1_0_data_acquisition.py, lines 713–725.

### Crossing targets and references

A separate sensitivity test used the same ten sites, five-minute sampling, two-hour histories and 2,870 matched one-hour endpoints on days 100–106. Origins were every 30 minutes, so this test has broader time coverage than Step 48. Only reference observations enter the spatial prediction. The held-out target enters the score.

| Target clock | AR(1) | Persistence | Phase prediction from archive residuals | Phase prediction from Step 48 residuals |
|---|---:|---:|---:|---:|
| Archive | 4.935 | 5.022 | 4.050 | 5.121 |
| Step 48 | 2.864 | 2.710 | 3.878 | 2.463 |

The same archive prediction correlates +0.527 with the required archive residual and −0.295 with the required Step 48 residual. Using the Step 48 target with an archive increment added to persistence gives 3.252 m. Matching both the observable and the forecast definition matters. A five-minute test on its own cannot establish position performance on the 30-second replay.

### Controlled positioning alternatives

These exploratory blind nonlinear solves used the same 12,730 successful fixes and 30-minute histories. All positioning arms used the same pre-gap wet delay. The first experiment estimated wet delay jointly with the clock in the history. The second held wet delay fixed in that history and in the live reference calculations as well. Within each experiment every method used the same clock definition.

| History and reference fit | Persistence 3D | AR(1) 3D | Trend only 3D | Network mean 3D | Distance 3D | Phase 3D |
|---|---:|---:|---:|---:|---:|---:|
| Joint clock and wet delay | 4.095 | 3.954 | 3.947 | 4.110 | 4.036 | 3.990 |
| Clock with wet delay held fixed | 3.804 | 3.811 | 3.811 | 3.852 | 3.846 | 3.831 |

On the joint fit, predicting the absolute residual from Step 48 references reduces the full-sky clock proxy RMS from 1.405 m for AR(1) to 1.350 m for phase TEP. The position error increases slightly. With three ranges and a fixed troposphere the prior supplies the missing clock constraint. Geometry and range errors determine how a given clock error affects the position. Optimising an unweighted full-sky clock metric alone can therefore select a weaker positioning method.

Fixing wet delay consistently narrows the difference between phase TEP and the strongest temporal control to about 2.7 cm. It improves the control too. These comparisons use the same seven development days, two origins per day, archived products and a previous-day phase matrix that includes the target. No independent holdout or live-service claim follows from them. The operational priority is to validate the clock definition against the navigation objective on fresh days, with the temporal controls receiving the identical preprocessing.

## Repairs and reproduction

- The ingestion layer reverses the erroneous 3.33564095 multiplier only for verified legacy files. Native regenerated clocks retain their declared units. The unwrapping period is one millisecond after conversion. The loader no longer uses the current target to choose the network branch.
- The corrected replay keys station caches to the raw observations, orbit, clock, SINEX inputs and processing code. The day checkpoint also includes dense archive hashes, the unit manifest, imported processing dependencies and run settings.
- Each origin uses pre-gap receiver quality and a matching phase calibration on the available reference product. The first completed five-minute reference interval is prorated to its overlap with the gap. The predictor holds between updates and rejects stale samples. Prorating assumes linear change inside that completed interval. The held-sample control measures sensitivity to this choice.
- Neighbour indices map back to the unscreened reference list. The two wide-band blind arms now use the nonlinear solver. Convergence-basin sampling counts epochs and has an independent random stream. A separate diagnostic uses SPP reference forecast errors.
- The sparse local date list cannot fill the two larger sweeps. For those sweeps only, 10,199 additional station-days from the same station roster were linked from the sibling RINEX project. The preparation script verifies the legacy snapshot and regular five-minute grid. It excluded 313 records with incompatible grids and one missing the precise field. Local dense files take precedence. The date selector never duplicates a date to reach a sample size.

The original archive, historical result files and release evidence ledgers remain unchanged by this investigation. Downstream release scripts that read the historical filenames will keep reporting their original figures. The corrected outputs and the supporting experiments are separate files in results/outputs.

Run from the TEP-PPP root in a compatible environment. This run used Python 3.14, NumPy 2.5.5 and SciPy 1.18.1. The project must have its local RINEX, SINEX, orbit and clock data. The separate supplement is needed only for the full-year date sweeps.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/diag/prepare_dense_replay.py
TEP_DENSE_SUPPLEMENT=data/replay2024 python scripts/steps/step_55_dense_outage_prediction.py
TEP_DENSE_SUPPLEMENT=data/replay2024 python scripts/steps/step_56_phase_predictive_bridge.py
TEP_STEP48_OUTPUT=step_48_position_replay_corrected.json TEP_STEP48_WORKERS=7 python scripts/steps/step_48_three_satellite.py
python scripts/diag/step48_paired_audit.py
python scripts/diag/step48_clock_observable.py
python scripts/diag/step48_clock_transfer.py
python scripts/diag/step48_spp_replay.py
python scripts/diag/step48_spp_replay.py --fixed-wet
python -m pytest -q
```
