# Serving contract: candidate models and switches

Everything behind these switches is **proposed, not validated for release**: xWhiff b2,
plate-location b, two copy changes and classifier rule iii. The live app (main `2916c01`) keeps the
shipped xWhiff (`whiff_model_grouped_training.joblib`), the shipped location model
(`rv_with_plateloc.joblib`) and argmax pitch labels; by the owner decision of 2026-12-14 no live
page, column or model output is removed, hidden or disabled. A candidate reaches the live app only
after an independent review, the confirmation window named in its pre-fit record, and Trevor's
explicit yes.

This file states what each switch changes and how the app serves each candidate model so that it
reproduces the predictions that were scored. Fit and scoring code:
`baseball/src/portal/app_model_improve.py` (`fit_candidate`, `trackman_predictors`, `aligned_rows`).
Records: `.agents/model-records/baseball/xwhiff/2026-12-14-improvement-prefit.md`,
`.agents/model-records/baseball/plate-location-rv/2026-12-14-improvement-prefit.md` and the
count-parse amendment `.agents/model-records/baseball/2026-12-18-count-parse-correction-results.md`.

## Switches

| Environment variable | Default | Effect when `1` |
|---|---|---|
| `PITCHER_APP_CANDIDATE_MODELS` | off | The xWhiff% column uses b2; the location surface uses b; the drift monitor adds the candidates' count, platoon and location inputs. |
| `PITCHER_APP_RV_LOCATION_COPY` | off | "Ideal Pitch Locations" is retitled "Predicted run value by location" with a caption. Copy only. |
| `PITCHER_APP_STUFF_LABEL` | off | Stuff+ is named "Stuff+" and its four pages carry a method credit to tjStuff+. Copy only. |
| `PITCHER_APP_RULE_III` | off | The shown pitch class is rule iii's (decision offsets) instead of the argmax. Not part of the proposed ship. |

Any value other than `1` (including unset) is off. `PITCHER_APP_DATA` (another TrackMan file) is a
data path, not a switch. `candidate_models.py` holds the switch names, loaders and candidate feature
code, `pitch_model.decide` reads the rule iii switch, and `streamlit_app.py` and `monitoring.py`
call the candidate code only behind the switches. On Streamlit Community Cloud a root-level secret
of the same name is exposed as an environment variable. The model and rule iii switches act inside
cached functions (`load_models`, `build_frame`), so a change to either needs an app restart.

- With `PITCHER_APP_RULE_III=1` and every other switch off the app serves review-fixes `f6b2fc5`
  byte for byte (frame and page renders; see Checks), apart from one caption line on the Data
  Diagnostics page that names the label rule.
- With every switch off the pitch labels are the live app's argmax, and every model output on the
  bundled TrackMan file equals live main `2916c01`'s.

**Proposed ship.** Merge this branch and set `PITCHER_APP_CANDIDATE_MODELS=1`,
`PITCHER_APP_RV_LOCATION_COPY=1` and `PITCHER_APP_STUFF_LABEL=1`; leave `PITCHER_APP_RULE_III`
unset. Unsetting a switch returns its part to the switch-off state.

**What also ships with every switch off** (review-fixes over live main `2916c01`, not behind a
switch): the Data Diagnostics page and `scripts/check_drift.py` (the drift monitor); Stuff+ named
"Stuff+ vs pitch type" in tables and titles and "Stuff+ (pitch shape, scaled within pitch type)" on
axes instead of "TJStuff+"; "Stuff+ n" and "xRV/100" columns; on the Pitch Classification page the
flagged pitches graded as their second type and a slider and sweeper split by batter hand; Stuff+
Over Time points labelled with their pitch counts; five scikit-learn pickles re-saved under 1.8.0
with identical predictions. One of these hides a live value: in the Pitch Metric AVG Table and the
Pitch Classification tables a Stuff+ or xRV/100 mean over fewer than 30 graded pitches shows "-",
where live main shows the mean (Stuff+ Over Time still draws it, hollow). That predates the
2026-12-14 owner decision and is left as review-fixes has it, for the owner to rule on.

## Bundles

| | xWhiff b2 | plate-location b |
|---|---|---|
| App path | `models/candidate_xwhiff_b2.joblib` | `models/candidate_rv_location_b.joblib` |
| sha256 | `2363341faa7ab406836b60f9c6d78049a109262d50f0c7a5e7d69bf48f35777e` | `77bd6926a6c457ca6f7ad7c6b6132d7336055b6658b5322a33ea2a7c79e12b30` |
| Origin | portal `333e707` (bytes unchanged since `00a06aa`), `validation/app_model_improve/whiff/candidate.joblib` | portal `09e0277`, `validation/app_model_improve/rv/candidate.joblib` |
| Contents | dict: `part`, `spec`, `estimator`, `features`, `status: development` | same |
| Estimator | LightGBM 4.6.0 `LGBMClassifier` (binary) | LightGBM 4.6.0 `LGBMRegressor` |
| Prediction | `estimator.predict_proba(X)[:, 1]` | `estimator.predict(X)` |

The app copies are byte-identical to the scored files (same sha256 as each run's `MANIFEST.sha256`).
The corrected-count re-run refit b from the same training rows; its leaf values differ from the
`00a06aa` bundle (`04c11b3b...`) only in the last digits (multithreaded float summation), and the two
predict within 1.4e-17 runs of each other on all 24,586 held-out TruMedia and 6,249 held-out TrackMan
pitches. The served copy is the re-run's, which reproduces its scored predictions exactly.
`candidate_models.load` refuses a file whose sha256, `part`, `spec` or feature list differs; with the
model switch on, a refused bundle stops the app at load instead of serving a different model.
Runtime pins match the scoring venv: lightgbm 4.6.0, scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.4,
joblib 1.5.3.

## Development evidence (corrected 2025 counts)

Development evidence only: every number comes from the held-out 2025 rows of the corrected-count
re-runs (portal `333e707` for b2, `09e0277` for b; `scores.json`, `heldout_development`). No 2026
TrackMan or TruMedia row exists yet, so no confirmation window has run, and the scorer marks both
candidates "development candidate, not release eligible". Gains are the shipped model's loss minus
the candidate's (positive favors the candidate), with 95% pitcher-bootstrap intervals. The TruMedia
rows take `is_fastball` from the TruMedia pitch type, so these numbers do not depend on the app's
classifier or on rule iii.

| Candidate, held-out 2025 TruMedia | Rows | Gain over the shipped model | Calibration slope |
|---|---|---|---|
| b2, all pitchers | 10,739 swings, 227 pitchers | +0.0217 [0.0163, 0.0272] log loss per swing | 1.126 [1.015, 1.252] |
| b2, proven new | 1,456 swings, 41 pitchers | +0.0275 [0.0178, 0.0405] log loss per swing | |
| b, all pitchers | 24,586 pitches, 228 pitchers | +0.00120 [0.00103, 0.00139] runs^2 per pitch | 1.153 [1.097, 1.215] |
| b, proven new | 3,470 pitches, 41 pitchers | +0.00131 [0.00102, 0.00159] runs^2 per pitch | |

Both all-pitcher calibration slopes exclude 1: the predictions are slightly too compressed. b's R2
is 0.0331 [0.0289, 0.0373] against the shipped model's 0.0077 [0.0032, 0.0117]. The upper bound of
b's all-pitcher interval is 0.0013949 in `scores.json`, which rounds to 0.00139 (0.00140 in the
count-parse summary comes from rounding 0.001395 a second time).

## Inputs

All inputs are built from the loaded TrackMan file with the app's capitalized headers, in the column
order below (the estimator was fit on named columns in this order). Physics inputs come from
`pitch_model.stuff_features`, the same function the scorer called for its TrackMan rows.

| Input | b2 | b | App-side source and construction | Units, sign |
|---|---|---|---|---|
| `start_speed` | 1 | 1 | `Relspeed` | mph |
| `spin_rate` | 2 | 2 | `Spinrate` | rpm |
| `extension` | 3 | 3 | `Extension` | ft |
| `az` | 4 | 4 | `Inducedvertbreak` | in |
| `ax` | 5 | 5 | `Horzbreak`, negated for LHP | in, pitcher-handedness mirrored |
| `x0` | 6 | 6 | `-Relside * 12`, then negated for LHP | in, TruMedia RelX convention, mirrored |
| `z0` | 7 | 7 | `Relheight * 12` from the raw release height (`relheight_uncleaned`, before the team smoothing) | in |
| `speed_diff` | 8 | | `start_speed` minus the pitcher's fastball reference mean speed | mph |
| `az_diff` | 9 | | `az` minus the reference mean `az` | in |
| `ax_diff` | 10 | | `ax` minus the reference mean `ax` (after mirroring) | in |
| `is_fastball` | 11 | | 1.0 when the shown shape (`Pitch_shape`) is four-seam or sinker, else 0.0 | 0/1 |
| `PX` | | 8 | `Platelocside`, negated for LHP (as `tests/golden.py` `rv_inputs`) | ft, pitcher-handedness mirrored |
| `PZ` | | 9 | `Platelocheight` | ft |
| `balls` | 12 | 11 | `Balls`; must be 0 to 3 | count |
| `strikes` | 13 | 12 | `Strikes`; must be 0 to 2 | count |
| `same_side` | 14 | 10 | 1.0 when the first letters of `Batterside` and `Pitcherthrows` match, 0.0 when they differ, missing unless both are L or R | 0/1 |

Fastball reference: per pitcher (`Pitcherid`, else `Pitcher`), the most-used of the four-seam and
sinker shapes in `Pitch_shape_ref` (the highest-probability class, no decision offsets), ties to the
faster; means of `start_speed`, `az`, `ax` over that shape. It is computed over the whole frame
passed in, which in the app is the whole loaded file (`build_frame` scores before any date or
pitcher filter), as for the shipped xWhiff and Stuff+.

Handedness convention: every lateral input is mirrored so that a left-hander's pitch reads as a
right-hander's (`ax`, `x0`, `PX`). This matches the training loader, which mirrors TruMedia `HorzBrk`,
`RelX` and `PX` for LHP and then serves `PX` as minus the mirrored TruMedia `PX`. `same_side` is
platoon, not pitcher hand. `same_side` differs from `golden.rv_inputs` only on rows whose batter hand
is not L or R: the shipped model scores those as opposite-side (0), the candidates leave them
missing, and the scorer dropped them.

## Context policy (count and platoon)

b2 and b condition on the observed count and platoon of each pitch, so neither is a pure pitch-shape
grade. The app serves them exactly as scored:

- **xWhiff% (b2).** Each pitch is scored at its own count and platoon. The column is 100 times the
  mean of the per-pitch probabilities over the pitcher's scored pitches of that type, the same
  aggregation as the shipped xWhiff. The value is a whiff probability given a swing, averaged over
  all pitches (not only swings), so it moves with the count and platoon mix the pitcher faced. A
  standardized count and platoon mix is a different column and an open choice for the reviewer and
  Trevor.
- **Location surface (b).** For the selected pitch type: the medians of the seven physics inputs over
  that type's pitches in the current selection; a grid of `PX` from -2 to 2 ft and `PZ` from 0.5 to
  4.5 ft in 0.05 ft steps; `same_side` 1 for the left panel and 0 for the right; at each point the
  prediction averaged over the count mix, weights equal to each real count's share of that type's
  pitches in the selection (0-0 alone when no pitch has a real count). Display is unchanged: `PX`
  flipped back for LHP, colour scale -0.1 to 0.1 runs per pitch. The per-pitch predictions are the
  scored model; the median-shape grid and the count weighting are display choices, not scored.

## Outputs and scale

- b2: probability of a whiff given a swing, 0 to 1, raw LightGBM output (no recalibration).
- b: run value per pitch, delta run expectancy from the batter's view (lower is better for the
  pitcher), the target scale of `data/raw/run_values.csv`, raw LightGBM output.

## Fallbacks

- A pitch with any input missing or non-finite, or a count outside 0-3 balls and 0-2 strikes, gets no
  candidate prediction (NaN). Nothing is imputed and the shipped model is never mixed into a candidate
  column. NaN pitches drop out of the xWhiff% mean; a pitch type with none shows a blank cell.
- A missing `Balls`, `Strikes`, `Batterside`, `Pitcherthrows`, `Platelocside` or `Platelocheight`
  column makes the dependent input missing for every row, so the candidate output is NaN.
- A pitch the classifier leaves unclassified is graded with `is_fastball` 0, as in the scored run and
  for the shipped xWhiff.
- Any error inside the xWhiff block leaves the whole column NaN (the app's existing rule: xWhiff never
  blocks a page).
- Location surface: when the selected type's physics medians are not all finite the page shows "No
  data available for the selected pitch type."

## Copy switch

With `PITCHER_APP_RV_LOCATION_COPY=1` the page "Ideal Pitch Locations" is listed and titled
"Predicted run value by location" with this caption (review 4 finding R4-LIVE-CAUSAL; proposed,
awaiting Trevor's yes):

> Predicted run value (batter view: lower is better for the pitcher) at each plate location for this
> pitch's typical shape. This is a model association, not validated, and it does not show that aiming
> at a spot changes results.

The page, its controls and its surface are otherwise unchanged; the copy applies with either model.

## Stuff+ label switch

The live app (main `2916c01`) names the grade "TJStuff+" ("TJ Stuff+" on the colorbar). That is the
name of Thomas Nestico's MLB model (`tnestico/tjstuff_plus`, MIT, created 2024-10-27, a model of a
pitch's expected run value from its physical characteristics). This app's Stuff+ follows that method
but is trained on NCAA pitches and scaled within pitch family. Review-fixes already shows "Stuff+ vs
pitch type"; with `PITCHER_APP_STUFF_LABEL=1` the Stuff+ columns, the Pitch Classification caption and
the Stuff+ Over Time title read "Stuff+", and the four pages that show Stuff+ values (Pitch Metric AVG
Table, Pitch Classification, Break Plot - Stuff+, Stuff+ Over Time) carry this caption under the
page title:

> Stuff+ follows the method of Thomas Nestico's tjStuff+ (github.com/tnestico/tjstuff_plus), an MLB
> model of a pitch's expected run value from its physical characteristics. This version is trained on
> NCAA pitches and scaled to mean 100, SD 10 within pitch family.

Copy only: no value, page, column or control changes, and every other page renders as with the switch
off. Axis titles keep "Stuff+ (pitch shape, scaled within pitch type)". `pitcher_reports.py` (its page
is not in the navigation) keeps its own "Stuff+ vs type" header.

## Rule iii switch

Rule iii (review-fixes `efa08b5` and `6faf847`) shows the class with the highest log-probability plus
a fixed per-class offset (FB 0, CT +0.5, SL -0.5, CB +0.25, CH +0.5) instead of the most probable
class. The probabilities, the 0.6 flag on the shown class's probability, the runner-up grading and
the Stuff+ fastball reference (always the highest-probability class) are the same under both rules.
Rule iii is an open owner decision and not part of the proposed ship, so it sits behind
`PITCHER_APP_RULE_III`, default off (`pitch_model.decide`).

- Off: the shown class is the argmax of the shipped probabilities, as on the live app, and every
  model output on the bundled TrackMan file (labels, shapes, confidences, flags, Stuff+, xWhiff, run
  value; 8,523 rows) equals the `2916c01` fixture.
- On: review-fixes `f6b2fc5` byte for byte, apart from the Data Diagnostics rule line below. On the
  bundled file it moves the class of 704 of 8,302 scored pitches (the shape of 1,273, the fastball
  flag of 233) and raises the flagged count from 1,774 to 1,813.
- The Pitch Classification caption names the rule in use, and under either setting a Data
  Diagnostics caption line (`monitoring.rule_note`) says which rule its class-mix, low-confidence
  and AutoPitchType checks use. Those checks compare with training rates under the same rule:
  `reference_profile.json` keeps rule iii's at the top level and adds the argmax rates in
  `classifier.argmax` (`scripts/build_reference.py --add-only`, which first checks that today's
  training rows reproduce the stored rule iii rates; the argmax rates equal the `5e9b298` reference
  built before rule iii).
- xWhiff b2 interaction: the scorer ran review-fixes' `pitch_model.py`, so b2's TrackMan predictions
  were scored on rule iii labels. b2 reads the label only through `is_fastball` (the fastball
  reference does not move), so with rule iii off b2 differs from its scored prediction on 33 of the
  2,657 held-out TrackMan swings (largest difference 0.144), each a pitch whose shown shape's
  fastball flag differs between the two rules. The TruMedia evidence above does not use the app
  classifier (its `is_fastball` comes from the TruMedia pitch type). b reads no label.

## Drift monitor (candidate inputs)

With `PITCHER_APP_CANDIDATE_MODELS=1` the Data Diagnostics page and `scripts/check_drift.py` add a
"Candidate input" group for the candidates' inputs beyond pitch physics
(`candidate_models.CONTEXT_INPUTS`): `balls`, `strikes` and `same_side` (b2 and b), `PX` and `PZ`
(b). The loaded side is `candidate_models.context_inputs`, the function that builds the served
inputs, over every pitch of the loaded file with a finite value. The physics inputs both candidates
share with Stuff+ are already in the "Stuff+ input" group. Switch off, the group and its caption
line are absent and the page is unchanged.

Reference and method are the existing monitor's: aggregates only in `models/reference_profile.json`
(`candidates`, written by `scripts/build_reference.py --add-only`), from the same 2025 TruMedia
export as the Stuff+ scale reference (`portal.stuff_velo.load` at portal `7cd9484`, which reads the
corrected count parse: 24,851 pitches, 228 pitchers), built as `app_model_improve` served them to
the candidates (`PX` is minus the LHP-mirrored TruMedia `PX`; platoon from batter and pitcher hand).
These are not the candidates' training rows (the 2021 to mid-2024 training file). The Stuff+ block
of the same file predates the count and key fixes (17,031 rows) and is left as is, since rebuilding
it changes the served page. The reference drops waste pitches (|PX| over 2.5 ft, PZ outside 0 to
5 ft), so wild pitches in a TrackMan file count as outside its range.

| Check, per input | Warn above | Alert above | Reference value |
|---|---|---|---|
| Share outside the reference's 1st to 99th percentile | 0.05 | 0.10 | its own share: 0.02 for `PX` and `PZ`, 0 for `balls`, `strikes`, `same_side` |
| PSI over the reference's decile edges (distinct edges only: 3 for a count, 2 for `same_side`) | 0.10 | 0.25 | 0 |

A check on fewer than 200 pitches shows its n and no status, as every other check.

On the bundled TrackMan file (8,523 pitches) with the switch on: `PX` share outside 0.066 (warn),
PSI 0.037; `PZ` 0.078 (warn), PSI 0.058; `same_side` PSI 0.443, `balls` 0.648, `strikes` 0.742
(alert); every count and platoon value is in range. The bundled file is mostly bullpen and practice
pitches (PitchCall "Undefined" on 67%), with 82% of pitches at 0 balls against 44% in the reference
and 82% same-side (of pitches with both hands known) against 52%, so the count and platoon inputs
the candidates condition on are largely placeholders there. That is what the alerts report.

## Checks

Everything in this section was run at `8c273c1`, the last commit that changes code, models or
tests; the commits after it change only this file.

Test suite: `python -m pytest tests -q` in the pinned venv (`baseball/.venv`) with `PORTAL_ROOT` at
the portal checkout (`baseball/`, branch `unreviewed/pitch-models-review-1207`, at `d7df0cd` when
these ran) and no BLAS thread cap: `47 passed, 49 warnings in 202.44s (0:03:22)`. Every portal file
the suite and the scripts below read (`validation/app_model_improve/`, `validation/xwhiff/`,
`src/portal/` modules other than the new `location_plus.py` and `pitching_plus.py`) is unchanged
since `7cd9484`, where the drift reference was built. The stored-fixture tests compare exactly, and
a thread cap such as `OMP_NUM_THREADS=4` moves the classifier's probabilities in the last bits and
fails them. What the suite checks:

- `test_candidate_serving.py`: every switch defaults off; each bundle is the scored file (sha256 and
  `MANIFEST.sha256`); every held-out TrackMan row of both candidates (2,657 b2 swings, 6,249 b
  pitches), rebuilt from the raw TrackMan files through the app's own classifier, `stuff_features`
  and `candidate_models` with rule iii on, reproduces the scored prediction (tolerance 1e-9), and
  with rule iii off b2 moves only on pitches whose fastball flag differs between the two rules; a
  fixed sample of 2,000 held-out TruMedia rows per candidate reproduces the scored prediction
  through the app bundle; with rule iii alone on every page of a 600-row sample renders the same
  elements as review-fixes `f6b2fc5` (serialized protos, the random pandas Styler id blanked) apart
  from the Data Diagnostics rule line; the rule line names argmax with every switch off; with the
  model switch on every page renders and the xWhiff% column and the location surface change; the
  copy switch renames and captions the location page only; the label switch renames Stuff+ and
  adds the credit on its four pages only.
- `test_model_outputs.py`: with every switch off every model output on the bundled file equals the
  `2916c01` fixture; with rule iii on every change is the decision rule.
- `test_app_logic.py`: the second-label grading and the cutter-primary case under both rules; the
  candidate input checks run only with the candidate models, at the stated thresholds, in the app and
  the CLI; the reference file holds aggregates only.

Independent scripts (the earlier verifier's method, kept outside the repo), same commit:

- Switch-off identity with live main: with every switch off, the eight model outputs on the bundled
  TrackMan file (class, shape, pitch type, shown-class probability, flag, Stuff+, xWhiff, run value)
  equal the `2916c01` fixture on all 8,523 pitches through `tests/golden.py` (0 mismatches in every
  output), and the app's own `build_frame` gives the same class, shape, pitch type, probability,
  flag, Stuff+ and xWhiff on all 8,523 (0 mismatches).
- Identity with review-fixes, rule iii alone on: `build_frame` on the scorer's TrackMan frame (both
  master files to 2025-11-20, 19,828 pitches, 225 columns) equals `f6b2fc5`'s exactly. Page renders
  on the bundled file, 12 pages for All Pitchers and one pitcher from the same path (24 renders),
  equal `f6b2fc5`'s on 24 of 24 once the rule line is set aside; that line appears once on each Data
  Diagnostics render and nowhere else.
- Every switch off against review-fixes: the frame differs only in label-dependent columns (class on
  1,541 pitches, shape on 2,405, Stuff+ on 1,586, xWhiff and xRV/100 on 539, runner-up columns on
  3,540, flag on 111) and the Stuff+ fastball reference shape is identical; all 24 renders differ (the
  labels), and the rule line names argmax.
- Rendering: with the proposed ship (model, copy and label switches) and with all four switches on,
  all 12 pages render with no exception and no warning that `f6b2fc5` lacks; the location page keeps
  its place in the list under its new title.
- Switch-on parity on the scorer's frame: the model switch changes only the xWhiff column, under
  either rule. With rule iii on, b2 equals the scored prediction on all 2,657 held-out swings and b on
  all 6,249 held-out pitches (difference 0). With rule iii off (the proposed ship), b is still equal
  on all 6,249 and b2 differs on 33 of 2,657 (largest 0.144); across the whole frame b2 moves on 534
  pitches, every one of them a pitch whose fastball flag differs between the two rules (539 do). The
  shipped xWhiff behaves the same way: equal to its scored values with rule iii on, 33 swings differ
  (largest 0.016) with it off.

The held-out frame is the union of both TrackMan master files to 2025-11-20; the app loads one file
with no date cut. Frame-dependent inputs (classifier shapes, fastball references) are computed over
the loaded file in the app, as they are for the shipped models; parity is proven on the scorer's
frame. On the app's own file (pitcher-app master only), which holds 1,046 of the 2,657 b2 rows and
2,499 of the 6,249 b rows, b matches on all 2,499 (it has no frame-dependent input). b2 matches on
921 and differs on 125 with rule iii on (largest 0.103, 99th percentile 0.041), and matches on 907
and differs on 139 with it off (largest 0.144, 99th percentile 0.094), from the fastball reference
and per-pitcher shape split over a different set of pitches.
