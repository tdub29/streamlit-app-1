# Serving contract: candidate models and switches

Trevor approved the ship on 2026-12-21: the model switch (xWhiff b2 and plate-location b), the
location copy and the Stuff+ label. The ship configuration below turns those three on when this
branch is merged. b2 and b are development candidates: their evidence is held-out 2025 data, and
the confirmation window their pre-fit records name (the first 2026 export with pitch results) has
not run. Classifier rule iii, the small-sample blanking and the review display layouts are not in
the ship and stay off. Until the merge the live app (main `2916c01`) keeps the shipped xWhiff
(`whiff_model_grouped_training.joblib`), the shipped location model (`rv_with_plateloc.joblib`)
and argmax pitch labels; by the owner decision of 2026-12-14 no live page, column or model output
is removed, hidden or disabled without Trevor's explicit yes. With every switch forced off this
branch shows every live page, name, value and layout as main `2916c01` shows it, plus the
additions listed below.

This file states what each switch changes and how the app serves each candidate model. b has no
frame-dependent input, so it reproduces its scored predictions on any file that holds the pitch. b2's fastball-relative inputs depend on the file the
app loads, so its TrackMan evidence was re-scored on the app's own frame, where the app shows exactly
the predictions that were scored (Development evidence). Fit and scoring code:
`baseball/src/portal/app_model_improve.py` (`fit_candidate`, `trackman_predictors`, `aligned_rows`).
Records: `.agents/model-records/baseball/xwhiff/2026-12-14-improvement-prefit.md`,
`.agents/model-records/baseball/plate-location-rv/2026-12-14-improvement-prefit.md` and the
count-parse amendment `.agents/model-records/baseball/2026-12-18-count-parse-correction-results.md`.

## Switches

| Environment variable | Unset (ship configuration) | Effect when on |
|---|---|---|
| `PITCHER_APP_CANDIDATE_MODELS` | on | The xWhiff% column and the per-pitch xWhiff column on Raw Data use b2 on every pitch it can score and the shipped xWhiff on the rest; a pitch type with no xWhiff on any pitch shows "-" instead of 0.0; the location surface uses b; the drift monitor adds the candidates' count, platoon and location inputs. |
| `PITCHER_APP_RV_LOCATION_COPY` | on | "Ideal Pitch Locations" is retitled "Predicted run value by location" with a caption. Copy only. |
| `PITCHER_APP_STUFF_LABEL` | on | The grade is named "Stuff+" wherever the live app names it, and its four pages carry a method credit to tjStuff+. Copy only. |
| `PITCHER_APP_RULE_III` | off | The shown pitch class is rule iii's (decision offsets) instead of the argmax. |
| `PITCHER_APP_SMALL_SAMPLE_BLANK` | off | A Stuff+ or xRV/100 mean over fewer than 30 graded pitches is blank: "-" in the Pitch Metric AVG Table and the report table, an empty ("None") cell in the Pitch Classification tables; with the review display on, it is drawn hollow in Stuff+ Over Time. |
| `PITCHER_APP_REVIEW_DISPLAY` | off | The review-fixes layouts of three live elements: the longer Pitch Classification caption and a flagged-pitch table with each pitch's second type and its grades (renamed columns, two decimals); Stuff+ Over Time with each mean's pitch count; the report's release point in inches. |

**Ship configuration.** Trevor approved the ship on 2026-12-21 ("ok ya all live fixes good"). Streamlit
Community Cloud secrets are set in its dashboard, so the ship is committed instead:
`candidate_models.SHIPPED` turns on the model, copy and label switches whenever their variable is
unset, and every other switch is off unless set. Merging this branch is the ship. Rollback without a
code change: set a shipped switch's variable to `0` (on Streamlit Community Cloud, a root-level secret
of the same name, which Streamlit exposes as an environment variable); a code revert of the merge
also restores main `2916c01`. Only `1` (surrounding whitespace ignored) turns a switch on when its
variable is set; anything else, including an empty value, is off. `PITCHER_APP_DATA` (another
TrackMan file) is a data path, not a switch. `candidate_models.py` holds the switch names, the ship
configuration, the loaders and the candidate feature code, `pitch_model.decide` reads the rule iii
switch, and `streamlit_app.py`, `monitoring.py` and `pitcher_reports.py` call the switched code only
behind the switches. The model and rule iii switches act inside cached functions (`load_models`,
`build_frame`), so a change to either needs an app restart.

- With every switch forced off (each variable set to `0`) the pitch labels are the live app's argmax,
  every model output on the bundled TrackMan file equals live main `2916c01`'s, and every page renders
  as on `2916c01` apart from the additions below (see Checks).
- With `PITCHER_APP_RULE_III=1` and every other switch off the scored frame (labels, shapes,
  confidences, Stuff+, xWhiff) equals review-fixes `f6b2fc5`'s; the pages show those labels with the
  live names and layouts, and the Pitch Classification caption switches to the one that describes
  rule iii.
- With no variable set the app serves exactly what the model, copy and label switches serve together.

**Additions** (shown with every switch forced off; nothing live changes): the Data Diagnostics page and its
navigation entry, with `scripts/check_drift.py` (the drift monitor); "Stuff+ n" and "xRV/100"
columns in the Pitch Metric AVG Table and the Pitch Classification summary; the "Slider and sweeper
by batter hand" header and table on Pitch Classification; seven Raw Data columns (`Pitch_shape_2`,
`Pitchtype_2`, `Pitch_confidence_2`, `Pitch_shape_ref`, `xRV_100`, `Stuff_plus_2`, `xRV_100_2`); a
"Stuff+ n" column in the report table (the report is not in the navigation). Five scikit-learn
pickles are re-saved under 1.8.0 with identical predictions (no displayed change).

## Switch-off sweep against live main

Every page was rendered for All Pitchers and one pitcher on the bundled TrackMan file, at live main
`2916c01` and at `aec3c10` (this branch before the sweep), both with every switch off, from the same
path, and every element compared (text, table values and displayed strings, figure titles, labels,
legends and drawn data). The report path (`pitcher_reports.compute_bottom_row_summary`, the
Post-Series Report, not in the navigation on either) raises `KeyError: 'Delta_run_exp'` on the
bundled file at both commits, so it was compared by code. The app has no export or download call of
its own; the only export path is st.dataframe's built-in CSV download and copy of the tables compared
here.
Every difference found, and how it is handled now:

| Where | Difference at `aec3c10` | Now |
|---|---|---|
| Pitch Metric AVG Table | "TJStuff+" column renamed "Stuff+ vs pitch type" | live name; "Stuff+" only with the label switch |
| Pitch Metric AVG Table | Stuff+ and xRV/100 means over fewer than 30 pitches blanked | small-sample switch |
| Pitch Metric AVG Table | "Stuff+ n" and "xRV/100" columns | addition |
| Pitch Classification | caption rewritten | live caption; the longer one with the review display switch, or with rule iii on, which it describes |
| Pitch Classification summary | "Stuff_plus" column renamed; means under 30 blanked; "Stuff+ n" and "xRV/100" added | live name ("Stuff+" with the label switch); blanking with the small-sample switch; additions |
| Pitch Classification flagged table | columns renamed ("Shown type", "Shown prob."), values rounded to two decimals, second type and grades added | live table; the review table with the review display switch |
| Pitch Classification | "Slider and sweeper by batter hand" header and table | addition (its means blanked only with the small-sample switch) |
| Break Plot - Stuff+ | colorbar "TJ Stuff+" renamed | live label; "Stuff+" with the label switch |
| Stuff+ Over Time | title and y axis renamed; the line plot replaced by points labelled with pitch counts, thin means hollow, the empty "unclassified" series left out of the legend | live plot; the review plot with the review display switch (hollow points also need the small-sample switch); names follow the label switch |
| Raw Data | `tj_stuff_plus` column renamed `Stuff_plus` | live name; `Stuff_plus` with the label switch |
| Raw Data | seven added columns | addition |
| Navigation | Data Diagnostics page | addition |
| Report table (by code) | "Stuff+" header renamed "Stuff+ vs type"; "-" under 30; RelZ and RelX converted from feet to inches with the TruMedia sign; "Stuff+ n" added | live header; "-" with the small-sample switch; inches with the review display switch; addition |

No other page differed (Pitch Locations - RHH/LHH, Break Plot - Movement Profile, Release Plot,
Release Angles, Tilt Plots, Ideal Pitch Locations). After the change the same sweep finds only the
additions (see Checks).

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
model switch on, a refused or missing bundle stops the app at load instead of serving a different
model. The page then shows only the load error, which reads "Could not load TrackMan data from <file>:"
followed by the bundle's own message (its file name and "does not match its pinned sha256", or the
missing path); setting `PITCHER_APP_CANDIDATE_MODELS=0` serves the live models again.
Runtime pins match the scoring venv: lightgbm 4.6.0, scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.4,
joblib 1.5.3.

## Development evidence (corrected 2025 counts)

Development evidence only: the first table comes from the held-out 2025 rows of the corrected-count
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

**b2 on the frame the app serves** (verification finding B1; amendment of 2026-12-21 to the xWhiff
record, committed before scoring at harness `24fdaf97`, results at `f0fd8b01`; code and outputs at
portal `3dc963b`, private branch `unreviewed/b2-app-frame-rescore-1221`). The 2025 scorer built b2's
TrackMan rows from the union of both TrackMan masters to 2025-11-20; the app builds its frame from the
one file it loads, with no date cut, so the per-pitcher fastball reference behind `speed_diff`,
`az_diff` and `ax_diff` differs there. b2 was scored once more on the app's own frame (the bundled
pitcher-app master through `build_frame` at `211b21f`, ship configuration) on the 1,046 held-out
TrackMan swings that file holds, from 21 pitchers. Reported, not decisive:

| b2 against the shipped xWhiff on the app's frame | Rows | Gain over the shipped model | Calibration slope |
|---|---|---|---|
| Served predictions | 1,046 swings, 21 pitchers | +0.0346 [0.0162, 0.0514] log loss per swing | b2 1.25 [0.97, 1.56]; shipped 0.83 [0.56, 1.08] |
| 2025 scorer's predictions, same swings | 1,046 swings, 21 pitchers | +0.0353 [0.0177, 0.0510] log loss per swing | |

The shipped xWhiff here is the app author's model as the live app serves it (log loss 0.5332 per
swing against b2's 0.4986); it over-predicts whiff by 0.047 per swing [0.016, 0.076] on these swings.
On this frame the Raw Data page shows exactly the b2 that was scored, on all 1,046 swings, and b2
scored every one of them (no shipped fallback). The served predictions differ from the 2025 scorer's
on 139 of the 1,046 (largest 0.144), the frame dependence the re-score accounts for.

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
grade. The app builds each pitch's inputs as the scorer did:

- **xWhiff% (b2).** Each pitch is scored at its own count and platoon. A pitch b2 cannot score (see
  Fallbacks) keeps the shipped xWhiff the live app shows for it, so the per-pitch column mixes the two
  models only where b2 has no prediction. The column is 100 times the mean of the per-pitch values over
  the pitcher's pitches of that type, the same aggregation as the shipped xWhiff. The value is a whiff
  probability given a swing, averaged over all pitches (not only swings), so it moves with the count
  and platoon mix the pitcher faced. A standardized count and platoon mix is a different column and
  an open choice for the reviewer and Trevor.
- **Location surface (b).** For the selected pitch type: the medians of the seven physics inputs over
  that type's pitches in the current selection; a grid of `PX` from -2 to 2 ft and `PZ` from 0.5 to
  4.5 ft in 0.05 ft steps; `same_side` 1 for the left panel and 0 for the right; at each point the
  prediction averaged over the count mix, weights equal to each real count's share of that type's
  pitches with a real count in the selection (0-0 alone when no pitch has a real count). Display is unchanged: `PX`
  flipped back for LHP, colour scale -0.1 to 0.1 runs per pitch. The per-pitch predictions are the
  scored model; the median-shape grid and the count weighting are display choices, not scored.

## Outputs and scale

- b2: probability of a whiff given a swing, 0 to 1, raw LightGBM output (no recalibration).
- b: run value per pitch, delta run expectancy from the batter's view (lower is better for the
  pitcher), the target scale of `data/raw/run_values.csv`, raw LightGBM output.

## Fallbacks

- A pitch with any b2 input missing or non-finite, or a count outside 0-3 balls and 0-2 strikes, gets
  no b2 prediction; nothing is imputed. Its xWhiff is the shipped model's, so no pitch and no pitch type
  loses the value the live app shows. A pitch type with no xWhiff from either model shows "-" in
  xWhiff% with the model switch on (live shows 0.0 there, which reads as a 0% whiff rate). Per-pitch b
  predictions get no fallback: they only feed the surface.
- A missing `Balls`, `Strikes`, `Batterside` or `Pitcherthrows` column makes b2's count or platoon
  input missing for every row, so every pitch keeps its shipped xWhiff. On the location page, missing
  counts leave the surface at 0-0 (Context policy), a missing `Batterside` leaves it unchanged, and a
  missing `Platelocside` stops the page at the live code that flips `PX` for left-handers, as on main
  `2916c01`; a missing `Platelocheight` stops main's page there too, where this branch draws the b
  surface.
- A pitch the classifier leaves unclassified is graded with `is_fastball` 0, as in the scored run and
  for the shipped xWhiff.
- An error while computing the shipped xWhiff leaves the column NaN (the live rule: xWhiff never blocks
  a page). An error while computing b2 keeps the shipped column and logs a warning.
- Location surface: when the selected type's physics medians are not all finite the page shows "No
  data available for the selected pitch type."

## Copy switch

With the copy switch on (the ship configuration) the page "Ideal Pitch Locations" is listed and
titled "Predicted run value by location" with this caption (review 4 finding R4-LIVE-CAUSAL;
approved for the ship 2026-12-21):

> Predicted run value (batter view: lower is better for the pitcher) at each plate location for this
> pitch's typical shape. This is a model association, not validated, and it does not show that aiming
> at a spot changes results.

The page, its controls and its surface are otherwise unchanged; the copy applies with either model.

## Stuff+ label switch

The live app (main `2916c01`) names the grade "TJStuff+" ("TJ Stuff+" on the colorbar). That is the
name of Thomas Nestico's MLB model (`tnestico/tjstuff_plus`, MIT, created 2024-10-27, a model of a
pitch's expected run value from its physical characteristics). This app's Stuff+ follows that method
but is trained on NCAA pitches and scaled within pitch family. With the switch off every live name
stays (`candidate_models.LIVE_STUFF_NAMES`): "TJStuff+" in the Pitch Metric AVG Table, the Stuff+
Over Time title and axis, "TJ Stuff+" on the Break Plot - Stuff+ colorbar, "Stuff_plus" in the Pitch
Classification tables and `tj_stuff_plus` as the Raw Data column. With the label switch on (the
ship configuration) each reads "Stuff+" (the Raw Data column `Stuff_plus`), and the four pages that show Stuff+ values
(Pitch Metric AVG Table, Pitch Classification, Break Plot - Stuff+, Stuff+ Over Time) carry this
caption under the page title:

> Stuff+ follows the method of Thomas Nestico's tjStuff+ (github.com/tnestico/tjstuff_plus), an MLB
> model of a pitch's expected run value from its physical characteristics. This version is trained on
> NCAA pitches and scaled to mean 100, SD 10 within pitch family.

Copy only: no value, page or control changes, and every page other than those four and Raw Data
renders as with the switch off. The report table's header is "Stuff+" either way, as live.

## Small-sample switch

The live app shows every Stuff+ mean however few pitches it rests on. Review-fixes blanked a Stuff+
or xRV/100 mean over fewer than `pitch_model.MIN_STUFF_N` (30) graded pitches; that now needs
`PITCHER_APP_SMALL_SAMPLE_BLANK=1`. It applies to the Pitch Metric AVG Table, the Pitch
Classification summary and slider and sweeper tables, and the report table ("-"), and with the
review display switch it draws those means hollow and grey in Stuff+ Over Time. The "Stuff+ n"
columns show the counts either way. Not part of the ship.

## Review display switch

`PITCHER_APP_REVIEW_DISPLAY=1` restores three review-fixes layouts of live elements: the Pitch
Classification caption that names the label rule and describes Stuff+ and xRV/100, with a
flagged-pitch table that adds each pitch's second type and its Stuff+ and xRV/100 (columns renamed
"Shown type", "Shown prob.", values to two decimals); Stuff+ Over Time drawn as points labelled with
their pitch counts; and the report's RelZ and RelX in inches with the TruMedia sign (live: feet, as
TrackMan reports them). Off, each is as on main `2916c01`. Not part of the ship.

## Rule iii switch

Rule iii (review-fixes `efa08b5` and `6faf847`) shows the class with the highest log-probability plus
a fixed per-class offset (FB 0, CT +0.5, SL -0.5, CB +0.25, CH +0.5) instead of the most probable
class. The probabilities, the 0.6 flag rule (on the shown class's probability), the runner-up rule
(the second class under the rule in use) and the Stuff+ fastball reference (always the
highest-probability class) are the same under both rules; the runner-up values move with the shown
class.
Rule iii is an open owner decision and not part of the ship, so it sits behind
`PITCHER_APP_RULE_III`, off unless set to `1` (`pitch_model.decide`).

- Off: the shown class is the argmax of the shipped probabilities, as on the live app, and every
  model output on the bundled TrackMan file (labels, shapes, confidences, flags, Stuff+, xWhiff, run
  value; 8,523 rows) equals the `2916c01` fixture.
- On: the scored frame equals review-fixes `f6b2fc5`'s (pages keep the live names and layouts unless
  their own switches are on). On the bundled file rule iii moves the class of 704 of 8,302 scored
  pitches (the shape of 1,273, the fastball flag of 233) and raises the flagged count from 1,774 to
  1,813.
- With rule iii on, the Pitch Classification caption is the longer one that names the rule (the
  live caption describes argmax), and under either setting a Data Diagnostics caption line
  (`monitoring.rule_note`) says which rule its class-mix, low-confidence and AutoPitchType checks
  use. Those checks compare with training rates under the same rule:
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
- With rule iii on, one pitcher's two-pitch curveball group makes the live confidence-ellipse code on
  Release Angles - Command Analysis log a console RuntimeWarning (square root of a slightly negative
  eigenvalue); the page still renders. Not in the ship; any guard there is live code and would need the
  switch-off render check.

## Drift monitor (candidate inputs)

With the model switch on (the ship configuration) the Data Diagnostics page and
`scripts/check_drift.py` add a "Candidate input" group for the candidates' inputs beyond pitch physics
(`candidate_models.CONTEXT_INPUTS`): `balls`, `strikes` and `same_side` (b2 and b), `PX` and `PZ`
(b). The loaded side is `candidate_models.context_inputs`, the function that builds the served
inputs, over every pitch of the loaded file with a finite value. The physics inputs both candidates
share with Stuff+ are already in the "Stuff+ input" group. With the model switch forced off, the
group and its caption line are absent and the page is unchanged.

Reference and method are the existing monitor's: aggregates only in `models/reference_profile.json`
(`candidates`, written by `scripts/build_reference.py --add-only`), from the same 2025 TruMedia
export as the Stuff+ scale reference (`portal.stuff_velo.load` at portal `7cd9484`, which reads the
corrected count parse: 24,851 pitches, 228 pitchers), built as `app_model_improve` served them to
the candidates (`PX` is minus the LHP-mirrored TruMedia `PX`; platoon from batter and pitcher hand).
These are not the candidates' training rows (the 2021 to mid-2024 training file), so the group's
range checks read "share outside reference p1 to p99" and the page caption says its Training
column is this reference. The Stuff+ block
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

Everything in this section was run at `09d42d9`, the last commit that changes code, models or tests
(HEAD `211b21f` during the runs); the commits after it change only this file and `README.md`.

Test suite: `python -m pytest tests -q` in the pinned venv (`baseball/.venv`) with `PORTAL_ROOT` at
the portal checkout (`baseball/`, branch `unreviewed/pitch-models-review-1207` at `11cd468`) and no
BLAS thread cap: `55 passed, 49 warnings in 1296.36s (0:21:36)`. Every portal file the suite reads
(`validation/app_model_improve/`, `validation/xwhiff/`, the `src/portal/` modules it imports) is the
same as at `7cd9484`, where the drift reference was built. The stored-fixture tests compare exactly,
and a thread cap such as `OMP_NUM_THREADS=4` moves the classifier's probabilities in the last bits
and fails them. The smoke tests set no switch variable, so they render every page in the ship
configuration on real, single-pitch, missing-column, empty and unknown-pitcher files. What the rest
checks:

- `test_candidate_serving.py`:
  - Ship configuration: with no variable set exactly the model, copy and label switches are on; `0`
    turns a shipped switch off; when a variable is set only `1` (whitespace ignored) turns it on.
  - Bundles: each app bundle has the pinned sha256, part, spec and features, and with the portal
    checkout equals its run's `MANIFEST.sha256` entry.
  - TrackMan parity: every held-out TrackMan row of both candidates (exactly 2,657 b2 swings and
    6,249 b pitches; `predictions_heldout.csv.gz` matches its `MANIFEST.sha256`), rebuilt from the raw
    TrackMan files through the app's own classifier, `stuff_features` and `candidate_models` with rule
    iii on, reproduces the scored prediction (tolerance 1e-9); with rule iii off b2 moves only on
    pitches whose fastball flag differs between the two rules. TruMedia: a fixed sample of 2,000
    held-out rows per candidate reproduces the scored prediction through the app bundle.
  - Drift thresholds are the stated ones (0.05 and 0.10, 0.10 and 0.25, 200 pitches).
  - Every switch forced off (each variable `0`): live main `2916c01` and this branch, rendered from
    one path on a 600-row sample, show on all 11 live pages the same text, the same figure text and
    drawn point counts, and tables with the same values, displayed strings and table settings; the
    sidebar is the same plus the Data Diagnostics entry, and the only extra table columns are the
    listed additions on their own tables.
  - No variable set renders every page as the model, copy and label switches set to `1` do.
  - Model switch: the location page draws one image with two 81 by 81 surfaces and no "No data
    available" text, every other element as with the switch off; on a file where one pitcher's
    pitches have no real count (b2 cannot score them), that pitcher's per-pitch xWhiff and xWhiff% are
    the shipped values, the other pitcher's xWhiff% changes to b2's, no live value is lost and no
    pitch type shows 0.0.
  - Label switch: each page's live name is in its figure text or table columns with the switch off
    and gone with it on; figure texts and tables are otherwise equal (values and displayed strings,
    columns renamed), every other element is unchanged, and the credit is on its four pages only.
  - Small-sample switch: the Pitch Metric AVG Table, the Pitch Classification summary and the slider
    and sweeper table blank exactly the means over fewer than 30 pitches; every other cell and
    element is unchanged. The copy switch retitles and captions the location page only; the review
    display switch changes only Pitch Classification and Stuff+ Over Time; the Data Diagnostics rule
    line names argmax with every switch forced off.
- `test_model_outputs.py`: with rule iii off every model output on the bundled file equals the
  `2916c01` fixture; with rule iii on every change is the decision rule.
- `test_app_logic.py`: the report table with both display switches on ("-" under 30, release point
  in inches) and off (every mean shown, release point in feet as live); the second-label grading and
  the cutter-primary case under both rules; the candidate input checks run only with the model switch,
  at the stated thresholds, in the app and the CLI; the reference file holds aggregates only.

Independent scripts (kept outside the repo), same commit:

- Full-file sweep against live main: every page for All Pitchers and one pitcher on the bundled file,
  `2916c01` and this branch rendered from the same path, every switch forced off. Every live element
  is present with the same text, table values and displayed strings, figure titles, axis labels,
  legends and drawn data; the only differences are the additions listed above (the same list as the
  `d6d74e1` sweep, line for line). The report path raises `KeyError: 'Delta_run_exp'` on the bundled
  file at both commits.
- Ship render on the full file (no variable set): all 12 pages for both selections (24 renders) with
  no exception and no warning element; the location page is titled "Predicted run value by
  location" and draws its surface; in the Pitch Metric AVG Table the one group that shows 0.0 with
  the switches off (no xWhiff on any pitch) shows "-", and no group shows 0.0.
- Switch-off identity of the model outputs: with every switch forced off, the eight outputs on the
  bundled file equal the `2916c01` fixture on all 8,523 pitches through `tests/golden.py`, and the
  app's own `build_frame` gives the same class, shape, pitch type, probability, flag, Stuff+ and
  xWhiff on all 8,523 (0 mismatches in every column).
- Rule iii against review-fixes, on the scorer's TrackMan frame (both master files to 2025-11-20,
  19,828 pitches, 225 columns): with only rule iii on, `build_frame` equals `f6b2fc5`'s exactly. With
  every switch forced off it differs from it only in label-dependent columns: class and confidence on
  1,541 pitches, shape and pitch type on 2,405, flag on 111, runner-up labels on 3,540 and their
  grades on 1,956 (Stuff+) and 865 (xRV/100), Stuff+ on 1,586, xRV/100 and xWhiff on 539; the Stuff+
  fastball reference shape is identical.
- Switch-on parity on the same frame: the model switch changes only the xWhiff column, under either
  rule. With rule iii on, b2 equals the scored prediction on all 2,657 held-out swings and b on all
  6,249 held-out pitches (difference 0). With rule iii off (the ship), b is still equal on all 6,249
  and b2 differs on 33 of 2,657 (largest 0.144); across the whole frame the xWhiff column moves on
  539 pitches between the two rules, exactly the 539 whose fastball flag differs. The shipped xWhiff
  behaves the same way: equal to its scored values with rule iii on, 33 swings differ (largest 0.016)
  with it off.
- b2 on the app's own frame (Development evidence): the re-score script, at portal `e68413e` against
  this commit's `build_frame`, found the Raw Data page in the ship configuration showing the re-scored
  b2 on all 1,046 held-out swings the bundled file holds (largest difference 0.0), with no shipped
  fallback.

The scorer's held-out frame is the union of both TrackMan master files to 2025-11-20; the app loads
one file with no date cut, and frame-dependent inputs (classifier shapes, fastball references) are
computed over the loaded file, as for the shipped models. b has no frame-dependent input: the serving
verification of `fe07fe8` found it equal to its scored prediction on all 2,499 of its held-out pitches
in the bundled file, and its code has not changed since. b2's served predictions on that file differ
from the 2025 scorer's on 139 of 1,046 swings, which is why its TrackMan evidence was re-scored there.
