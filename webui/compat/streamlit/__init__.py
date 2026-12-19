"""`import streamlit` inside MitoSuite resolves to webui.st (see webui/__init__.py)."""
import sys

from webui import st as _st

sys.modules["streamlit"] = _st
sys.modules["streamlit.components"] = _st.components
sys.modules["streamlit.components.v1"] = _st.components.v1

if "pytest" in sys.modules:
    import types

    from webui import testing as _testing
    sys.modules["streamlit.testing"] = types.ModuleType("streamlit.testing")
    sys.modules["streamlit.testing.v1"] = _testing
