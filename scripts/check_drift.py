"""Check a TrackMan CSV against the classifier and Stuff+ training data.

    python scripts/check_drift.py data/raw/usd_baseball_TM_master_file.csv [--json out.json]

Exit 0: no check past its alert threshold. Exit 1: at least one alert. Exit 2: the file cannot
be read or lacks the columns the models score. With the model switch on (the ship configuration, unless
PITCHER_APP_CANDIDATE_MODELS is set to 0) it also checks the candidate models' count, platoon and
plate-location inputs, as the app does (SERVING.md).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import candidate_models  # noqa: E402
import monitoring  # noqa: E402
import pitch_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--json", type=Path, help="also write the check table here")
    a = ap.parse_args(argv)
    try:
        df = monitoring.read_trackman(a.csv)
    except Exception as exc:  # noqa: BLE001  unreadable input is exit 2, never a traceback
        print(f"cannot read {a.csv}: {exc}", file=sys.stderr)
        return 2
    miss = monitoring.missing_columns(df)
    if miss or df.empty:
        print(f"{a.csv}: {'missing columns ' + ', '.join(miss) if miss else 'no rows'}", file=sys.stderr)
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = {"classifier": joblib.load(APP / "models" / pitch_model.CLASSIFIER_FILE),
                  "stuff": joblib.load(APP / "models" / pitch_model.STUFF_FILE)}
        if candidate_models.enabled():
            models |= {"whiff_b2": candidate_models.load("whiff"), "rv_b": candidate_models.load("rv")}
        table = monitoring.run_checks(df, models, monitoring.load_reference())
    if a.json:
        table.to_json(a.json, orient="records", indent=1)
    flagged = table[table["Status"].isin(["warn", "alert"])]
    print(flagged.to_string(index=False) if len(flagged) else "no check past its warn threshold")
    result = monitoring.overall(table)
    print(f"{a.csv}: {len(df):,} pitches; {result} ({(table['Status'] == 'alert').sum()} alert, "
          f"{(table['Status'] == 'warn').sum()} warn, {(table['Status'] == 'ok').sum()} ok)")
    return 1 if result == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
