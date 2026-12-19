"""Haplogroup and regional distribution of human mtDNA samples.

The haplogroup comes from HaploGrep 3 on PhyloTree Build 17 (rCRS): the whole path of the tree is
compared with the sample, so one shared variant never assigns a haplogroup and the quality says how well
the sample fits. The regional table shows how frequent the assigned lineage is in each region; it is
not an estimate of the sample's own origin.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st
from Bio import SeqIO

from common import haplogroups as hg
from common.variants import normalize

RCRS_GB = Path(__file__).resolve().parent / "data" / "homo_sapiens-mitNC_012920.gb"
GEO_DATA_PATH = Path(__file__).resolve().parents[0] / "data" / "haplogroup_geo_phylotree.csv"
SAMPLE_COLUMNS = ("seq_id", "sample", "sample_id", "SampleID", "id")


@st.cache_data(show_spinner=False)
def load_geo() -> pd.DataFrame:
    """haplogroup, region, frequency (%) — one row per haplogroup and region with a value."""
    df = pd.read_csv(GEO_DATA_PATH, dtype=str)
    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")
    df = df.dropna(subset=["frequency"])
    return df.drop_duplicates(["haplogroup", "region"])[["haplogroup", "region", "frequency"]]


@lru_cache(maxsize=1)
def _rcrs() -> str:
    return str(next(SeqIO.parse(str(RCRS_GB), "genbank")).seq).upper()


def samples_from_table(df: pd.DataFrame) -> tuple[dict[str, list[str]], list[str]]:
    """sample -> HaploGrep polymorphisms, and the mutation strings that could not be read."""
    col = next((c for c in SAMPLE_COLUMNS if c in df.columns), None)
    groups = df.groupby(df[col].astype(str), sort=False) if col else [("sample", df)]
    samples, bad = {}, []
    rcrs = _rcrs()
    for sid, part in groups:
        polys = []
        for m in part["mutation"].dropna().astype(str):
            p = hg.to_haplogrep(normalize(m, rcrs))
            (polys.extend(p) if p else bad.append(m))
        samples[str(sid)] = list(dict.fromkeys(polys))
    return samples, bad


def regional(geo: pd.DataFrame, haplogroup: str) -> tuple[str | None, pd.DataFrame]:
    """Frequencies of the assigned haplogroup, or of its closest ancestor in the table."""
    have = set(geo["haplogroup"])
    for node in hg.lineage(haplogroup):
        if node in have:
            t = geo[geo["haplogroup"] == node][["region", "frequency"]]
            return node, t.sort_values("frequency", ascending=False).reset_index(drop=True)
    return None, pd.DataFrame(columns=["region", "frequency"])


def main():
    st.title("Haplogroup and Regional Distribution (human mtDNA)")
    st.caption(
        "Haplogroups by **HaploGrep 3** (Schönherr et al. 2023) on **PhyloTree Build 17** "
        "(van Oven 2015), rCRS coordinates. Each haplogroup is scored over its whole path in the tree, "
        "so the variants expected for it but absent from the sample lower the quality."
    )
    if not hg.available():
        st.error("HaploGrep 3 is not installed on this server, so no haplogroup is estimated. "
                 "Install it with `bash scripts/haplogrep/get_haplogrep3.sh`.")
        return

    uploaded = st.file_uploader(
        "Variants CSV with a 'mutation' column (m.3243A>G, m.8281_8289del, m.302_303insC; the "
        "Variant Calling output works). A 'seq_id' or 'sample' column separates samples.", type="csv")
    rng_text = st.text_input(
        "Sequenced range (rCRS positions)", f"1-{hg.RCRS_LEN}",
        help="Positions outside it are treated as unknown, not as rCRS. Control region only: "
             "16024-16569;1-576.")
    st.info("List **every** difference from the rCRS in that range, not only selected or pathogenic "
            "variants: a missing variant counts as the rCRS base.")
    if not uploaded:
        return

    try:
        variants = pd.read_csv(uploaded, dtype=str)
        rng = hg.parse_range(rng_text)
    except Exception as e:
        st.error(f"Could not read the input: {e}")
        return
    if "mutation" not in variants.columns:
        st.error("The CSV must contain a 'mutation' column.")
        return

    samples, bad = samples_from_table(variants)
    if bad:
        st.warning(f"{len(bad)} mutation string(s) not understood and left out: "
                   + ", ".join(dict.fromkeys(bad[:15])) + (" …" if len(bad) > 15 else ""))
    try:
        with st.spinner("Classifying with HaploGrep 3…"):
            rows = hg.classify(samples, rng)
    except Exception as e:
        st.error(str(e))
        return

    res = pd.DataFrame([{
        "Sample": r.get("SampleID", ""),
        "Haplogroup": r.get("Haplogroup", ""),
        "Quality": round(r["Quality"], 4),
        "Support": hg.quality_label(r["Quality"]),
        "Expected but absent": r.get("Not_Found_Polys", ""),
        "Found (path)": r.get("Found_Polys", ""),
        "Not explained (private / hotspot)": r.get("Remaining_Polys", ""),
    } for r in rows])
    st.subheader("Haplogroups")
    st.dataframe(res, use_container_width=True, hide_index=True)
    low = res[res["Quality"] < hg.MIN_QUALITY]
    if not low.empty:
        st.warning(
            f"{len(low)} sample(s) with quality below {hg.MIN_QUALITY:.2f}: the haplogroup shown is only "
            "the closest node, not a supported assignment (check 'Expected but absent', the range and "
            "whether the variant list is complete).")
    st.download_button("Download haplogroups CSV", res.to_csv(index=False).encode(),
                       file_name="haplogroups.csv", mime="text/csv", on_click="ignore")

    st.subheader("Regional distribution of the assigned lineage")
    st.caption(
        "Frequency (%) of the haplogroup in present-day populations, from MitoSuite's PhyloTree "
        "geography table; many subclades carry the values of their macro-haplogroup. It describes where "
        "the lineage is common today, not where the sample comes from. Low-quality samples are skipped.")
    geo = load_geo()
    shown = 0
    for r in rows:
        if r["Quality"] < hg.MIN_QUALITY:
            continue
        node, table = regional(geo, r["Haplogroup"])
        sid = r.get("SampleID", "")
        if node is None:
            st.write(f"**{sid}** ({r['Haplogroup']}): no regional data for this lineage.")
            continue
        shown += 1
        note = "" if node == r["Haplogroup"] else f" — values of ancestor **{node}**"
        st.markdown(f"**{sid}**: {r['Haplogroup']}{note}")
        c1, c2 = st.columns([2, 3])
        c1.dataframe(table.rename(columns={"frequency": "frequency (%)"}), hide_index=True,
                     use_container_width=True)
        c2.bar_chart(table.set_index("region")["frequency"])
    if shown:
        out = []
        for r in rows:
            if r["Quality"] >= hg.MIN_QUALITY:
                node, table = regional(geo, r["Haplogroup"])
                if node:
                    out.append(table.assign(sample=r.get("SampleID", ""), haplogroup=r["Haplogroup"],
                                            table_node=node))
        st.download_button("Download regional distribution CSV",
                           pd.concat(out).to_csv(index=False).encode(), file_name="regional_distribution.csv",
                           mime="text/csv", on_click="ignore")


if __name__ == "__main__":
    main()
