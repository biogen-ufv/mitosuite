"""Direct handoff bridge from MitoSuite to PhyloStudio (same server).

Mirrors MitoPhylo's PhyloStudio integration: POSTs a JSON payload (`tree_text`, optional
`dataset_csv`, and optional `renames`) to PhyloStudio's `/api/handoff` endpoint and renders
a one-click Streamlit button that opens PhyloStudio in a new tab (`/?handoff=<token>`),
with an offline JSON bundle download fallback if the service cannot be reached.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PUBLIC_URL = "https://biogen.crp.ufv.br/phylostudio"


def get_phylostudio_public_url() -> str:
    return os.getenv("PHYLOSTUDIO_PUBLIC_URL", DEFAULT_PUBLIC_URL).strip().rstrip("/") or DEFAULT_PUBLIC_URL


def get_phylostudio_api_candidates() -> List[str]:
    """Ordered base URLs to try for POST /api/handoff (internal URL first if configured)."""
    candidates: List[str] = []
    internal = os.getenv("PHYLOSTUDIO_INTERNAL_URL", "").strip().rstrip("/")
    if internal:
        candidates.append(internal)
    public_url = get_phylostudio_public_url()
    if public_url not in candidates:
        candidates.append(public_url)
    return candidates


def build_tree_handoff_payload(
    tree_text: str,
    title: str = "MitoSuite Tree",
    filename: str = "mitosuite_tree",
    source: str = "mitosuite",
    dataset_csv: Optional[str] = None,
    renames: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build a JSON payload accepted by PhyloStudio's POST /api/handoff endpoint."""
    payload: Dict[str, Any] = {
        "source": source,
        "title": title,
        "filename": Path(filename).stem or "mitosuite_tree",
        "tree_text": tree_text,
    }
    if dataset_csv and dataset_csv.strip():
        payload["dataset_csv"] = dataset_csv
    if renames:
        payload["renames"] = dict(renames)
    return payload


def send_to_phylostudio(payload: Dict[str, Any], timeout: int = 12) -> Tuple[bool, str, str]:
    """POST payload to PhyloStudio /api/handoff and return (ok, public_open_url, error_msg)."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    public_base = get_phylostudio_public_url()
    last_error = "Could not reach PhyloStudio."

    for base_url in get_phylostudio_api_candidates():
        endpoint = f"{base_url}/api/handoff"
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "MitoSuite/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                token = str(resp_data.get("token") or "").strip()
                if not token:
                    last_error = "PhyloStudio returned an empty handoff token."
                    continue
                open_url = f"{public_base}/?handoff={token}"
                return True, open_url, ""
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            last_error = f"HTTP {exc.code}: {detail or exc.reason}"
        except Exception as exc:
            last_error = str(exc)

    return False, "", last_error


def render_phylostudio_handoff_widget(
    payload: Any,
    key: str,
    button_label: str = "🎨 Send to PhyloStudio",
    open_label: str = "🚀 Open in PhyloStudio (new tab)",
    fallback_filename: Optional[str] = None,
    sig_hint: Optional[str] = None,
) -> None:
    """Render a Send -> Open in PhyloStudio widget inside `@st.fragment` so clicking Send
    never triggers a full page rerun or resets active Streamlit tabs.

    `payload` may be a dict or a zero-argument callable returning the payload dict (computed
    lazily only when the user clicks Send).
    """
    import streamlit as st

    if callable(payload):
        sig = hashlib.sha256((sig_hint or key).encode("utf-8")).hexdigest()[:16]
        get_payload = payload
    else:
        raw_preview = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        sig = hashlib.sha256(raw_preview).hexdigest()[:16]
        get_payload = lambda: payload

    cache_key = f"_phylostudio_links_{key}"
    err_key = f"_phylostudio_err_{key}"

    def _body() -> None:
        links_map = st.session_state.get(cache_key)
        if not isinstance(links_map, dict):
            links_map = {}

        cached_url = links_map.get(sig)
        if cached_url:
            st.link_button(open_label, url=cached_url, type="primary", use_container_width=True)
            st.caption("Ready! Click above to open the tree and delimitation tracks in PhyloStudio.")
            return

        if st.button(button_label, key=f"btn_ps_{key}_{sig}", use_container_width=True):
            with st.spinner("Sending tree and annotations to PhyloStudio..."):
                built = get_payload()
                ok, open_url, err = send_to_phylostudio(built)
            if ok:
                links_map[sig] = open_url
                st.session_state[cache_key] = links_map
                st.session_state.pop(err_key, None)
                st.link_button(open_label, url=open_url, type="primary", use_container_width=True)
                st.caption("Ready! Click above to open the tree and delimitation tracks in PhyloStudio.")
                return
            st.session_state[err_key] = (sig, err, built)

        err_state = st.session_state.get(err_key)
        if isinstance(err_state, tuple) and len(err_state) == 3 and err_state[0] == sig:
            _, err, built = err_state
            raw_bytes = json.dumps(built, ensure_ascii=False, indent=2).encode("utf-8")
            st.warning(
                f"Could not send automatically to PhyloStudio ({err}). "
                "You can download the bundle below and import it into PhyloStudio."
            )
            fname = fallback_filename or f"{built.get('filename') or 'phylostudio'}.phylocrex.json"
            st.download_button(
                label=f"📦 Download PhyloStudio bundle ({fname})",
                data=raw_bytes,
                file_name=fname,
                mime="application/json",
                key=f"dl_ps_fallback_{key}_{sig}",
                use_container_width=True,
                on_click="ignore",
            )

    if hasattr(st, "fragment"):
        st.fragment(_body)()
    else:
        _body()
