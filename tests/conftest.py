"""The pages import `streamlit`; in MitoSuite that name is the PhyloStudio compatibility layer in
webui/compat (the server puts it on the path). Do the same for the tests, so that
`python -m pytest -q tests` works as documented."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "webui" / "compat"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
