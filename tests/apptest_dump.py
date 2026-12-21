"""Render every page of an app copy headlessly and write each element's serialized proto, the
sidebar's, and each figure's text and drawn point counts.

    python tests/apptest_dump.py <app_dir> <trackman.csv> <out.pkl>

Run in a fresh interpreter per app copy (test_candidate_serving.py), so module and cache state
never leak between the copies being compared. Switches come from the caller's environment.
"""
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.text  # noqa: E402

FIGURES = []
_savefig = matplotlib.figure.Figure.savefig


def _record(fig, *args, **kwargs):
    """Keep what st.pyplot draws: every text string, and the point count of each collection."""
    FIGURES.append({"texts": [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()],
                    "points": [len(c.get_offsets()) for ax in fig.axes for c in ax.collections]})
    return _savefig(fig, *args, **kwargs)


matplotlib.figure.Figure.savefig = _record


def elements(node):
    children = getattr(node, "children", None)
    if children is None:
        return [(node.proto.DESCRIPTOR.full_name, node.proto.SerializeToString(deterministic=True))]
    return [b for key in sorted(children) for b in elements(children[key])]


def dump(app_dir: str, data: str) -> dict:
    from streamlit.testing.v1 import AppTest
    os.environ["PITCHER_APP_DATA"] = data
    at = AppTest.from_file(os.path.join(app_dir, "streamlit_app.py"), default_timeout=300)
    at.run()
    out = {}
    for page in at.sidebar.radio[0].options:
        FIGURES.clear()
        at.sidebar.radio[0].set_value(page).run()
        out[page] = {"exceptions": [e.value for e in at.exception], "warnings": [w.value for w in at.warning],
                     "titles": [t.value for t in at.title], "elements": elements(at.main),
                     "sidebar": elements(at.sidebar), "figures": list(FIGURES)}
    return out


if __name__ == "__main__":
    with open(sys.argv[3], "wb") as fh:
        pickle.dump(dump(sys.argv[1], sys.argv[2]), fh)
