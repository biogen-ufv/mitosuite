"""MitoSuite web interface: FastAPI server + PhyloStudio front end (HTML/CSS/JS).

st.py       the `st.*` API the analysis modules are written against, drawing PhyloStudio components
runtime.py  sessions, script runs, widget state, fragments and the messages sent to the browser
caching.py  st.cache_data / st.cache_resource
server.py   HTTP routes (page, runs, uploads, media, downloads)
shell.py    MitoSuite itself: module catalog, navigation, workspace panel, module dispatch
compat/     packages named `streamlit` and `streamlit_autorefresh` (put first on PYTHONPATH) that hand
            `import streamlit as st` over to st.py, so modules and queue workers need no edits
"""
