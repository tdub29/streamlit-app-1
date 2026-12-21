> **This repo is the source of the deployed TORERO PITCHING Streamlit dashboard.**
> An earlier snapshot of the app, from before the pitch classifier, is in
> [tdub29/baseball-analytics](https://github.com/tdub29/baseball-analytics) under `apps/pitcher/`.

# TORERO PITCHING

Streamlit dashboard for USD baseball pitcher analysis. The app loads TrackMan pitch-by-pitch data, labels every pitch with a pitch classifier, scores it with Stuff+, xRV/100 and xWhiff models, and shows pitch design, command and usage per pitcher and date range.

## Project overview

So much of this repo is thanks to the great work of Thomas Nestico, Kyle Bland, and Max Bay for providing examples of models or other essential code in their GitHub repos.

### Pages

- **Pitch Metric AVG Table**: per pitch type, pitch count and averages for velocity, spin, movement, release, extension and approach angles, with Stuff+, its pitch count and xRV/100.
- **Pitch Classification**: pitch counts, mean shown-class probability, Stuff+ and xRV/100 per pitch type; the flagged pitches (with `PITCHER_APP_REVIEW_DISPLAY`, also their second type and its grades); a slider and sweeper split by batter hand; a movement plot with flagged pitches marked.
- **Pitch Locations - RHH/LHH**: plate locations split by batter hand.
- **Break Plot - Movement Profile** and **Break Plot - Stuff+**: induced vertical and horizontal break by pitch type, and colored by Stuff+.
- **Release Plot - Tipping pitches?**: release side and height by pitch type.
- **Release Angles - Command Analysis**: confidence ellipses of release angles by pitch type.
- **Stuff+ Over Time**: mean Stuff+ by date and pitch type (with `PITCHER_APP_REVIEW_DISPLAY`, each point labelled with its pitch count).
- **Tilt Plots**: velocity and spin rate against tilt on a clock face, by pitch type.
- **Predicted run value by location** ("Ideal Pitch Locations" with the copy switch off): predicted run value over the plate for one pitch type, from the location model b (`models/candidate_rv_location_b.joblib`; `rv_with_plateloc.joblib` with the model switch off).
- **Raw Data**: the filtered TrackMan rows.
- **Data Diagnostics**: the loaded file against the data the classifier and Stuff+ were trained on (input ranges and PSI, predicted class mix, low-confidence rate, AutoPitchType disagreement, team codes), each check with its warn and alert thresholds.

### Pitch labels

- Pitch types come from `models/pitch_classifier.joblib`, a spline multinomial logit on fastball-relative TrackMan features, trained on 6,843 operator-tagged pitches from 41 pitchers. It scores five classes: fastball, cutter, slider, curveball and changeup.
- The shown class is the one with the highest probability, as on the live app. Under the rule iii candidate (`PITCHER_APP_RULE_III=1`, off by default; see `SERVING.md`) it is the one with the highest log-probability after a fixed offset per class: fastball 0, cutter +0.5, slider -0.5, curveball +0.25, changeup +0.5. The probabilities themselves are the model's either way.
- Each pitcher's fastballs, sliders and changeups are then split by shape into four-seam or sinker, slider or sweeper, and changeup or splitter.
- A pitch whose shown class has probability under 0.6 is flagged. It is also graded as its second type, the runner-up under the same rule (a Raw Data column; shown in the flagged table with `PITCHER_APP_REVIEW_DISPLAY`).
- The TrackMan `TaggedPitchType` is kept as a separate column and shown next to flagged pitches.

### Data inputs

- **TrackMan file**: `data/raw/usd_baseball_TM_master_file.csv` when present; set `PITCHER_APP_DATA` to load another TrackMan CSV. Without either, the app reads the same file from this repo on GitHub.
- **Columns the models read**: `RelSpeed`, `SpinRate`, `SpinAxis`, `InducedVertBreak`, `HorzBreak`, `RelHeight`, `RelSide`, `Extension` and `PitcherThrows` (headers are matched case-insensitively). Pitches missing any of them, with velocity outside 50 to 105 mph, or with spin rate of 0 are labelled `unclassified` and get no Stuff+.
- **Other files in `data/raw`**: arm angles (`armangle_final_fall_usd.csv`) and the percentile, count and run-value tables `pitcher_reports.py` uses (`pitch_metric_percentiles.csv`, `count_summary_table.csv`, `run_values.csv`).

### Models and artifacts

- **Pitch classifier**: `models/pitch_classifier.joblib` (see Pitch labels).
- **Stuff+**: `models/stuff_plus.joblib`, a LightGBM model of per-pitch run value from velocity, spin, extension, movement, release point and the differences from the pitcher's primary fastball. Stuff+ is scaled to mean 100 and SD 10 within each pitch type on 17,031 2025 pitches; the fastball reference is the pitcher's most-used four-seam or sinker by the classifier's shapes, with each pitch typed by its highest-probability class (no offsets). Release side is sign-flipped to match the TruMedia data it trained on. xRV/100 is the same model's run value per 100 pitches.
- **Whiff model**: `models/whiff_model_grouped_training.joblib` (xWhiff).
- **Run value model**: `models/rv_with_plateloc.joblib` (Ideal Pitch Locations).
- **Training-data reference**: `models/reference_profile.json`, aggregates only, written by `scripts/build_reference.py` from the models' training data. The Data Diagnostics page and `python scripts/check_drift.py <TrackMan CSV>` compare a file with it (CLI exit 1 on an alert, 2 on an unreadable file or missing columns).
- **Serving switches**: `PITCHER_APP_CANDIDATE_MODELS`, `PITCHER_APP_RV_LOCATION_COPY`, `PITCHER_APP_STUFF_LABEL`, `PITCHER_APP_RULE_III`, `PITCHER_APP_SMALL_SAMPLE_BLANK` and `PITCHER_APP_REVIEW_DISPLAY`. The ship configuration turns on the first three (xWhiff b2 with the shipped xWhiff where b2 cannot score, location model b, the location copy and the Stuff+ name and credit) unless their variable is set: `0` turns one off, with no code change. The other three are off unless set to `1`. With every switch forced off each live page shows as on main `2916c01`, plus additions. `SERVING.md` says what each switch changes, the candidate bundles and their development evidence, and how serving is checked.
- **Tests**: `python -m pytest tests -q` runs every page headless on real, single-pitch, missing-column, empty and unknown-pitcher files, checks the model outputs on the bundled TrackMan file against stored fixtures, the model files under the pinned scikit-learn, the copied feature code against a vendored reference, and the drift checks and CLI.
- **Supporting assets**: static images used in reports live in `assets/`.

## Project structure

```
.
├── assets/                 # Static assets (logos, images used in reports/apps)
│   └── images/
├── config/                 # Configuration notes
├── data/
│   └── raw/                # TrackMan file and lookup tables the app reads
├── docs/                   # Project documentation
├── models/                 # Model files and the training-data reference profile
├── scripts/                # build_reference.py, check_drift.py
├── tests/                  # pytest suite and fixtures
├── monitoring.py           # Loaded file vs training-data checks
├── pitch_model.py          # Pitch classifier + Stuff+ scoring
├── pitcher_reports.py      # Report generation module
├── streamlit_app.py        # Streamlit app entrypoint
└── requirements.txt
```

## Naming conventions

- **Files**: use `snake_case` for CSVs and model artifacts (e.g., `armangle_final_fall_usd.csv`).
- **Folders**: use short, descriptive names (`data/raw`, `models`, `assets/images`).
- **Python modules**: use `snake_case` (`streamlit_app.py`, `pitcher_reports.py`).

## How to run it on your own machine

1. Install the requirements

   ```
   pip install -r requirements.txt
   ```

2. Run the app

   ```
   streamlit run streamlit_app.py
   ```

## More projects

More of my work and contact details are at [twhite.dev](https://twhite.dev).
