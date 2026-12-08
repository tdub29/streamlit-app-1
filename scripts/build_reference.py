"""Write models/reference_profile.json from the models' training data (aggregates only).

Needs the portal checkout (tdub29/portal-app) and its gitignored TrackMan and TruMedia
exports: the classifier's training rows come from portal.pitch_classifier.prepare(load_trackman()),
the Stuff+ scale reference rows from portal.stuff_velo.load().

    python scripts/build_reference.py --portal ..
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import monitoring  # noqa: E402
import pitch_model  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(portal: Path) -> dict:
    sys.path.insert(0, str(portal / "src"))
    from portal import pitch_classifier as pc, stuff_velo as sv

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = joblib.load(APP / "models" / pitch_model.CLASSIFIER_FILE)
        stuff = joblib.load(APP / "models" / pitch_model.STUFF_FILE)

    raw = pc._read_union(pc.TRACKMAN_FILES, "PitchUID")
    t = pc.load_trackman()
    t["team"] = raw["PitcherTeam"].astype(str).to_numpy()
    tr = pc.prepare(t)
    proba = clf["model"].predict_proba(tr[clf["features"]].to_numpy())
    top, _ = pitch_model.decide(proba, clf["classes"])
    pred, conf = np.array(clf["classes"])[top], proba[np.arange(len(top)), top]
    auto = tr["auto"].notna().to_numpy()
    mix = lambda y: {k: float(np.mean(y == k)) for k in clf["classes"]}  # noqa: E731

    s = sv.load()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rv = stuff["model"].predict(s[stuff["features"]])
    splus = sv.scale_by_type(rv, s["pitch_type"], stuff["type_scale"])
    fam = sv._family(s["pitch_type"])

    files = [*pc.TRACKMAN_FILES, *sv.FILES, "pitcher-app/data/raw/run_values.csv"]
    return {
        "classifier": {
            "n_pitches": int(len(tr)), "n_pitchers": int(tr["pitcher"].nunique()),
            "dates": [str(tr["date"].min().date()), str(tr["date"].max().date())],
            "inputs": {c: monitoring.profile(tr[c]) for c in clf["features"]},
            "class_mix": mix(pred), "tag_mix": mix(tr["label"].to_numpy()),
            "low_conf_rate": float(np.mean(conf < clf["low_conf"])),
            "auto_disagree": float(np.mean(pred[auto] != tr["auto"].to_numpy()[auto])),
            "auto_n": int(auto.sum()),
            "teams": sorted(tr["team"].unique().tolist()),
        },
        "stuff": {
            "n_pitches": int(len(s)), "n_pitchers": int(s["pitcherId"].nunique()),
            "inputs": {c: monitoring.profile(s[c]) for c in stuff["features"]},
            "stuff_plus": {k: monitoring.profile(splus[fam == k]) for k in sorted(set(fam))},
        },
        "sources": {f: sha256(portal / f) for f in files if (portal / f).exists()}
                   | {f"models/{m}": sha256(APP / "models" / m)
                      for m in (pitch_model.CLASSIFIER_FILE, pitch_model.STUFF_FILE)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--portal", type=Path, default=APP.parent, help="portal-app checkout root")
    ap.add_argument("--out", type=Path, default=monitoring.REFERENCE)
    a = ap.parse_args()
    ref = build(a.portal.resolve())
    a.out.write_text(json.dumps(ref, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(a.out, ref["classifier"]["n_pitches"], ref["stuff"]["n_pitches"], sha256(a.out))
