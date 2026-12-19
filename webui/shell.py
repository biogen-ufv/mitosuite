"""MitoSuite on the web interface: the catalog for the sidebar and Home, navigation, the Workspace panel
and the module shown. The front end draws the navigation itself; here only the chosen module runs."""
from __future__ import annotations

import importlib

import streamlit as st

from webui import runtime

# page key -> (Python module, entry points tried in order)
PAGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "annotation": ("app_ringmap", ("main",)),
    "smithhunter": ("app_smithhunter", ("main",)),
    "smaug": ("app_smaug", ("main",)),
    "report": ("app_report", ("main",)),
    "diversity": ("app_diversity", ("main",)),
    "jobs": ("app_jobs", ("main",)),
    "phylo": ("app_phylo", ("main",)),
    "about": ("app_about", ("main",)),
    "mitosearch": ("app_mitosearch", ("main", "render_mitosearch_page", "run")),
    "viewer": ("app_viewer", ("render_genome_viewer", "main", "run")),
    "basicstats": ("app_basicstats", ("main", "render_basicstats_page", "run")),
    "order": ("app_mito_order", ("main", "render_mito_order_page", "run")),
    "mauve": ("app_mauve", ("main", "render_mauve_page", "run")),
    "crexlike": ("app_crexlike", ("main_crex_complete", "main", "run")),
    "qgo": ("app_qgo", ("main", "render_qgo_page", "run")),
    "qmgr": ("app_qmgr", ("main", "render_qmgr_page", "run")),
    "trna": ("app_trna", ("render_trna_module", "main", "run")),
    "rrna": ("app_rrna", ("render_mtdna_rrna_module", "main", "run")),
    "spacer": ("app_spacer", ("main", "render_spacer_page", "run")),
    "trf": ("trf.app_trf", ("main", "render_trf_page", "run")),
    "repeats": ("app_repeats", ("main", "render_repeats_page", "render_page", "run")),
    "protein": ("app_protein", ("main", "render_protein_page", "render_page", "run")),
    "repbase": ("app_repbase", ("main", "render_repbase_page", "run")),
    "dfam": ("app_dfam", ("main", "render_dfam_page", "run")),
    "snp": ("app_snp", ("main", "render_snp_page", "run")),
    "haplo": ("app_haplo", ("main",)),
    "rflp": ("app_rflp", ("main",)),
    "delimit": ("app_delimit", ("main",)),
    "mitomap": ("app_mitomap", ("main", "render_mitomap_page", "run")),
    "geo": ("app_geo", ("main", "render_geo_page", "run")),
    "mitofilter": ("app_mitofilter", ("main", "render_mitofilter_page", "render_page", "run")),
    "uniformization": ("app_uniformization", ("render_uniformization_page", "main", "run")),
    "header_cleaner": ("app_header_cleaner", ("render_header_cleaner_page", "main", "run")),
    "species": ("app_species", ("main", "render_species_page", "run")),
    "merge": ("app_merge", ("main", "render_merge_page", "run")),
    "gff_converter": ("gff_module", ("render_gff_converter", "main", "run")),
    "reorder": ("app_reorder", ("main", "render_reorder_page", "run")),
    "extract": ("app_extract", ("main", "render_extract_page", "run")),
    "removegbk": ("app_removegbk", ("run", "main", "render_removegbk_page")),
    "tbl": ("app_tbl", ("main", "render_tbl_page", "render_page", "run")),
}

# results the Basic Stats page drops when it is opened again (as in the previous interface)
_BASICSTATS = ("all_features", "cds_features", "species_order_data", "max_len", "rscu_df")


def catalog() -> dict:
    """Modules, hubs and version for the sidebar, the search box and Home."""
    from common.version import __version__
    from main import HUBS, MODULE_CATALOG, SIDEBAR_ANALYSIS
    return {"modules": [{"key": m["key"], "title": m["display_title"], "desc": m["desc"],
                         "category": m["category"], "keywords": m["keywords"]} for m in MODULE_CATALOG],
            "hubs": HUBS, "sidebar": SIDEBAR_ANALYSIS, "version": __version__}


def _first_page() -> str:
    q = st.query_params
    return ("annotation" if "job" in q else "smithhunter" if "shjob" in q else "jobs" if "rqjob" in q else "home")


def script() -> None:
    from common import maintenance, order_hub, workspace
    run = runtime.current()
    s = run.session
    maintenance.run()
    page = st.session_state.get("current_page")
    if page not in PAGES and page != "home":
        page = st.session_state["current_page"] = _first_page()
    if page != s.page:
        if s.page is not None and s.page != page and run.nav:
            for k in ("job", "rqjob", "shjob"):        # a job selection belongs to the page that opened it
                st.query_params.pop(k, None)
            if page == "basicstats":
                for k in _BASICSTATS:
                    st.session_state.pop(k, None)
        for root in ("main", "side"):
            run.clear_root(root)
        s.page = page
    run.send(["shell", {"page": page, "genomes": len(workspace.genomes())}])

    run.sidebar_root = "ws"
    try:
        workspace.sidebar_panel()
    finally:
        run.sidebar_root = "side"

    from main import HUB_OF
    if HUB_OF.get(page, {}).get("key") == "hub_order":
        order_hub.render_hub_header()
    else:
        order_hub.set_inactive()
    if page == "home":
        return
    name, entries = PAGES[page]
    module = importlib.import_module(name)
    for fn in entries:
        if hasattr(module, fn):
            getattr(module, fn)()
            return
    raise AttributeError(f"Module '{name}' has no entry point among {entries}")
