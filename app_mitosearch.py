import io
import re
import xml.etree.ElementTree as ET
from Bio import Entrez
import pandas as pd
import streamlit as st

from common import workspace


# NCBI identity of THIS session. Entrez.email / Entrez.api_key are process-wide globals: setting
# them made one user's e-mail and API key apply to every other user's requests.
_AUTH_KEY = "_ncbi_auth"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _ncbi_auth() -> dict:
    a = st.session_state.get(_AUTH_KEY, {})
    return {"email": a.get("email"), "api_key": a.get("api_key") or None}


@st.cache_data(show_spinner=False)
def to_excel(df: pd.DataFrame) -> bytes:
    """Converts a pandas DataFrame into an Excel file byte buffer."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
    return output.getvalue()


def fetch_sequences(accessions: list[str], rettype: str) -> str:
    """Fetches FASTA or GenBank records for a list of accessions from NCBI Entrez."""
    if not accessions:
        return ""
    acc_list_str = ",".join(accessions)
    handle = Entrez.efetch(**_ncbi_auth(),
        db="nucleotide", id=acc_list_str, rettype=rettype, retmode="text"
    )
    data = handle.read()
    handle.close()
    return data


def parse_sra_details(summary: dict) -> tuple[str, str, str, str, str, str, str]:
    """Extracts details from SRA XML handling multiple possible attributes for bases, file size, and BioProject/Voucher."""
    exp_xml = summary.get("ExpXml", "")
    runs_xml = summary.get("Runs", "")

    species_name = "Unspecified"
    strategy = "N/A"
    layout = "N/A"

    bioproject = summary.get("Bioproject") or summary.get("BioProject") or ""
    voucher = ""

    if exp_xml:
        try:
            root = ET.fromstring(f"<root>{exp_xml}</root>")

            org_elem = root.find(".//Organism")
            if org_elem is not None:
                species_name = org_elem.attrib.get(
                    "ScientificName"
                ) or org_elem.attrib.get("taxname", "Unspecified")
                voucher = (
                    org_elem.attrib.get("voucher")
                    or org_elem.attrib.get("specimen_voucher")
                    or org_elem.attrib.get("isolate")
                    or org_elem.attrib.get("strain")
                    or ""
                )

            strat_elem = root.find(".//LIBRARY_STRATEGY")
            if strat_elem is not None and strat_elem.text:
                strategy = strat_elem.text

            layout_elem = root.find(".//LIBRARY_LAYOUT")
            if layout_elem is not None and len(layout_elem) > 0:
                layout = layout_elem[0].tag

            if not bioproject:
                bio_elem = root.find(".//Bioproject")
                if bio_elem is None:
                    bio_elem = root.find(".//BioProject")
                if bio_elem is not None and bio_elem.text:
                    bioproject = bio_elem.text

            if not voucher:
                for v_tag in [
                    ".//Voucher",
                    ".//voucher",
                    ".//SPECIMEN_VOUCHER",
                    ".//Specimen_Voucher",
                    ".//Isolate",
                    ".//isolate",
                    ".//Strain",
                    ".//strain",
                ]:
                    v_elem = root.find(v_tag)
                    if v_elem is not None and v_elem.text:
                        voucher = v_elem.text
                        break
        except Exception:
            pass

    if bioproject and voucher:
        bioproject_voucher = f"{bioproject} ({voucher})"
    elif bioproject:
        bioproject_voucher = bioproject
    elif voucher:
        bioproject_voucher = voucher
    else:
        bioproject_voucher = "N/A"

    run_accessions = []
    total_bases = 0
    total_bytes = 0

    if runs_xml:
        try:
            root = ET.fromstring(f"<root>{runs_xml}</root>")
            for run_elem in root.findall(".//Run"):
                acc = run_elem.attrib.get("acc")
                if acc:
                    run_accessions.append(acc)

                for b_attr in ["total_bases", "bases", "total_spots"]:
                    val = run_elem.attrib.get(b_attr)
                    if val and val.isdigit():
                        total_bases += int(val)
                        break

                for s_attr in ["size", "bytes", "total_bytes", "file_size"]:
                    val = run_elem.attrib.get(s_attr)
                    if val and val.isdigit():
                        total_bytes += int(val)
                        break
        except Exception:
            pass

    run_code = (
        ", ".join(run_accessions) if run_accessions else summary.get("Id", "")
    )

    if total_bases >= 1_000_000_000:
        bases_str = f"{total_bases / 1_000_000_000:.2f} Gb"
    elif total_bases >= 1_000_000:
        bases_str = f"{total_bases / 1_000_000:.2f} Mb"
    elif total_bases > 0:
        bases_str = f"{total_bases:,} bp"
    else:
        bases_str = "N/A"

    if total_bytes > 0:
        size_gb = total_bytes / (1024**3)
        size_mb = total_bytes / (1024**2)
        if size_gb >= 1.0:
            size_str = f"{size_gb:.2f} GB"
        elif size_mb >= 1.0:
            size_str = f"{size_mb:.2f} MB"
        else:
            size_str = f"{total_bytes / 1024:.2f} KB"
    else:
        size_str = "N/A"

    return (
        species_name,
        run_code,
        bioproject_voucher,
        strategy,
        layout,
        bases_str,
        size_str,
    )


def parse_species_from_title(title: str) -> str:
    """Extracts species name from title if Organism field is empty."""
    for keyword in [
        " isolate",
        " strain",
        " voucher",
        " mitochondrion",
        " chromosome",
        " complete",
        " genome",
    ]:
        if keyword in title:
            title = title.split(keyword)[0]
    return title.strip()


def search_sra(
    query: str, platform: str, layout: str, source: str, max_results: int = 5000
) -> tuple[pd.DataFrame, str]:
    """Searches SRA raw sequences applying filters and extracting target fields."""
    query_parts = [f'("{query}"[Organism] OR "{query}")']

    if platform != "All":
        query_parts.append(f'"{platform}"[Platform]')
    if layout != "All":
        query_parts.append(f'"{layout}"[Layout]')

    if source == "DNA (GENOMIC)":
        query_parts.append('"GENOMIC"[Source]')
    elif source == "RNA (TRANSCRIPTOMIC)":
        query_parts.append('"TRANSCRIPTOMIC"[Source]')

    full_query = " AND ".join(query_parts)

    handle = Entrez.esearch(**_ncbi_auth(), db="sra", term=full_query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()

    ids = record.get("IdList", [])
    if not ids:
        return pd.DataFrame(), full_query

    summary_handle = Entrez.esummary(**_ncbi_auth(), db="sra", id=",".join(ids))
    summaries = Entrez.read(summary_handle)
    summary_handle.close()

    results = []
    for summary in summaries:
        sra_id = summary.get("Id", "")
        (
            species_name,
            run_code,
            bioproject_voucher,
            strategy,
            sra_layout,
            bases,
            size,
        ) = parse_sra_details(summary)
        link = f"https://www.ncbi.nlm.nih.gov/sra/{sra_id}"

        results.append({
            "Species": species_name,
            "Run Accession": run_code,
            "BioProject / Voucher": bioproject_voucher,
            "Strategy": strategy,
            "Layout": sra_layout,
            "Bases (Gb/Mb)": bases,
            "File Size": size,
            "SRA ID": sra_id,
            "NCBI Link": link,
        })

    return pd.DataFrame(results), full_query


def search_nucleotide(
    query: str, mode: str, min_len: int, max_results: int = 5000
) -> tuple[pd.DataFrame, str]:
    """Searches Nucleotide database applying scope filter and minimum sequence length (SLEN)."""
    len_filter = f" AND {min_len}:1000000000[SLEN]" if min_len > 0 else ""

    if mode == "Complete Mitochondrion":
        full_query = f'("{query}"[Organism] OR "{query}") AND (mitochondrion[Title] OR mitochondrial[Title]) AND (complete[Title] OR genome[Title]){len_filter}'
    else:
        full_query = f'("{query}"[Organism] OR "{query}") AND (mitochondrion[Title] OR mitochondrial[Title] OR gene_in_mitochondrion[PROP]){len_filter}'

    handle = Entrez.esearch(**_ncbi_auth(), db="nucleotide", term=full_query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()

    ids = record.get("IdList", [])

    if not ids and mode == "Complete Mitochondrion":
        full_query = f'"{query}" AND mitochondrion AND complete{len_filter}'
        handle = Entrez.esearch(**_ncbi_auth(),
            db="nucleotide", term=full_query, retmax=max_results
        )
        record = Entrez.read(handle)
        handle.close()
        ids = record.get("IdList", [])

    if not ids:
        return pd.DataFrame(), full_query

    summary_handle = Entrez.esummary(**_ncbi_auth(), db="nucleotide", id=",".join(ids))
    summaries = Entrez.read(summary_handle)
    summary_handle.close()

    results = []
    for summary in summaries:
        acc = summary.get("AccessionVersion", summary.get("Id", ""))
        title = summary.get("Title", "")
        species = summary.get("Organism", "").strip()
        if not species:
            species = parse_species_from_title(title)

        length = summary.get("Length", 0)
        link = f"https://www.ncbi.nlm.nih.gov/nuccore/{acc}"

        bioproject = summary.get("BioProject") or summary.get("Bioproject") or ""
        if not bioproject:
            extra = summary.get("Extra", "")
            if "PRJ" in extra:
                match = re.search(r"PRJ[A-Za-z0-9]+", extra)
                if match:
                    bioproject = match.group(0)

        voucher_info = ""
        v_match = re.search(
            r"(voucher|isolate|strain)\s+([\w\d\.\:\-]+)", title, re.IGNORECASE
        )
        if v_match:
            voucher_info = f"{v_match.group(1).capitalize()}: {v_match.group(2)}"

        if bioproject and voucher_info:
            bp_v_str = f"{bioproject} ({voucher_info})"
        elif bioproject:
            bp_v_str = bioproject
        elif voucher_info:
            bp_v_str = voucher_info
        else:
            bp_v_str = "N/A"

        results.append({
            "Species": species,
            "Accession": acc,
            "BioProject / Voucher": bp_v_str,
            "Title": title,
            "Size (bp)": length,
            "NCBI Link": link,
        })

    return pd.DataFrame(results), full_query


def check_species_has_mitogenome(species_name: str, min_len: int) -> bool:
    """Checks GenBank to see if species has a complete deposited mitogenome matching minimum length."""
    try:
        len_filter = f" AND {min_len}:1000000000[SLEN]" if min_len > 0 else ""
        query = f'"{species_name}"[Organism] AND (mitochondrion[Title] OR mitochondrial[Title]) AND (complete[Title] OR genome[Title]){len_filter}'
        handle = Entrez.esearch(**_ncbi_auth(), db="nucleotide", term=query, retmax=1)
        record = Entrez.read(handle)
        handle.close()
        count = int(record.get("Count", 0))
        return count > 0
    except Exception:
        return False


def get_sra_without_mitogenome(
    df_sra: pd.DataFrame, df_mito: pd.DataFrame, min_len: int
) -> pd.DataFrame:
    """Filters SRA records to keep only species without a complete mitogenome deposited in GenBank."""
    if df_sra.empty:
        return pd.DataFrame()

    confirmed_mito_species = (
        set(df_mito["Species"].dropna().unique())
        if not df_mito.empty
        else set()
    )
    unique_sra_species = df_sra["Species"].unique()
    species_without_mito = set()

    for sp in unique_sra_species:
        if sp == "Unspecified":
            continue
        if sp in confirmed_mito_species:
            continue
        if not check_species_has_mitogenome(sp, min_len):
            species_without_mito.add(sp)

    df_no_mito = df_sra[df_sra["Species"].isin(species_without_mito)].copy()
    return df_no_mito


def get_nc_duplicates_info(df: pd.DataFrame) -> tuple[pd.Series, int]:
    """Finds RefSeq accessions (NC_) that have an equivalent GenBank accession for the same species."""
    if df.empty or "Accession" not in df.columns or "Species" not in df.columns:
        return pd.Series([False] * len(df), index=df.index), 0

    species_clean = df["Species"].fillna("").astype(str).str.strip().str.lower()
    is_normal_acc = ~df["Accession"].astype(str).str.upper().str.startswith("NC_")
    species_with_normal = set(species_clean[is_normal_acc].unique())

    is_nc = df["Accession"].astype(str).str.upper().str.startswith("NC_")
    is_nc_dup = is_nc & species_clean.isin(species_with_normal)

    return is_nc_dup, int(is_nc_dup.sum())


def main():
    st.title("🧬 NCBI Taxonomic Search (SRA & Nucleotide)")

    # Session State Initialization
    if "mitosearch_results" not in st.session_state:
        st.session_state["mitosearch_results"] = None
    if "editor_key" not in st.session_state:
        st.session_state["editor_key"] = 0

    taxon = st.text_input(
        "Enter taxon for search (e.g., Panthera, Solanum, Felidae):"
    )

    # Search options & filters block
    with st.expander("⚙️ NCBI Parameters & Search Filters", expanded=True):
        col_api, col_sra, col_nucl = st.columns(3)

        with col_api:
            st.markdown("### 🔑 NCBI Settings")
            email = st.text_input(
                "Email (required by NCBI):", value="", placeholder="you@institution.org"
            ).strip()
            api_key = st.text_input(
                "NCBI API Key (Optional):", value="", type="password"
            )

        with col_sra:
            st.markdown("### 📦 SRA Filters")
            sra_platform = st.selectbox(
                "Platform:",
                options=[
                    "All",
                    "ILLUMINA",
                    "PACBIO_SMRT",
                    "OXFORD_NANOPORE",
                    "ION_TORRENT",
                    "BGISEQ",
                ],
            )
            sra_layout = st.selectbox(
                "Library Layout:", options=["All", "PAIRED", "SINGLE"]
            )
            sra_source = st.selectbox(
                "Source Material:",
                options=["All", "DNA (GENOMIC)", "RNA (TRANSCRIPTOMIC)"],
            )

        with col_nucl:
            st.markdown("### 🧬 Nucleotide Filters")
            filter_option = st.radio(
                "Nucleotide Search Scope:",
                options=["Complete Mitochondrion", "Any Mitochondrial Record"],
                index=0,
            )
            min_length = st.number_input(
                "Minimum sequence length (bp):",
                min_value=0,
                value=12000,
                step=1000,
                help="Defines the minimum length of the mitochondrial genome in base pairs (bp).",
            )

    st.session_state[_AUTH_KEY] = {"email": email, "api_key": api_key.strip()}
    email_ok = bool(_EMAIL_RE.match(email)) and not email.endswith("@example.com")
    if not email_ok:
        st.info("NCBI requires your e-mail address: fill it in under 🔑 NCBI Settings to search.")

    # Run the search
    if (
        st.button(
            "🔍 Search Records", type="primary", use_container_width=True,
            disabled=not email_ok,
        )
        and taxon
    ):
        with st.spinner("Executing NCBI Search..."):
            try:
                df_sra, q_sra = search_sra(
                    taxon, sra_platform, sra_layout, sra_source
                )
            except Exception as e:
                st.error(f"Error during SRA search: {e}")
                df_sra, q_sra = pd.DataFrame(), ""

            try:
                df_mito, q_mito = search_nucleotide(
                    taxon, filter_option, min_length
                )
                if not df_mito.empty:
                    df_mito.insert(0, "Select", True)
                    df_mito["Select"] = df_mito["Select"].astype(bool)
            except Exception as e:
                st.error(f"Error during Nucleotide search: {e}")
                df_mito, q_mito = pd.DataFrame(), ""

            try:
                df_no_mito = (
                    get_sra_without_mitogenome(df_sra, df_mito, min_length)
                    if not df_sra.empty
                    else pd.DataFrame()
                )
            except Exception as e:
                st.error(f"Error cross-referencing data: {e}")
                df_no_mito = pd.DataFrame()

            # Reset cached downloads on new search
            st.session_state.pop("cached_fasta", None)
            st.session_state.pop("cached_gbk", None)
            st.session_state.pop("cached_fasta_accs", None)
            st.session_state.pop("cached_gbk_accs", None)
            st.session_state["editor_key"] += 1
            st.session_state["mitosearch_results"] = {
                "taxon": taxon,
                "df_sra": df_sra,
                "q_sra": q_sra,
                "df_mito": df_mito,
                "q_mito": q_mito,
                "df_no_mito": df_no_mito,
                "min_length": min_length,
            }

    # Results
    if st.session_state["mitosearch_results"] is not None:
        res = st.session_state["mitosearch_results"]
        cur_taxon = res["taxon"]
        df_sra = res["df_sra"]
        df_mito = res["df_mito"]
        df_no_mito = res["df_no_mito"]

        # ----------------------------------------------------
        # 1. SRA Table
        # ----------------------------------------------------
        st.markdown("---")
        st.subheader("📦 1. SRA Records (Sequence Read Archive)")
        st.caption(f"**Executed SRA Query:** `{res['q_sra']}`")
        if not df_sra.empty:
            st.dataframe(
                df_sra,
                column_config={
                    "NCBI Link": st.column_config.LinkColumn("NCBI Link")
                },
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                label="📥 Download SRA Table (.xlsx)",
                data=to_excel(df_sra),
                file_name=f"{cur_taxon}_sra_records.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="btn_dl_sra", on_click="ignore"
            )
        else:
            st.info("No SRA records found with the selected filters.")

        # ----------------------------------------------------
        # 2. Mitogenome table (Nucleotide) with interactive selection
        # ----------------------------------------------------
        st.markdown("---")
        st.subheader("🧬 2. Mitochondrial Genomes in Nucleotide (GenBank)")
        st.caption(f"**Executed Nucleotide Query:** `{res['q_mito']}`")
        if not df_mito.empty:
            if "Select" not in res["df_mito"].columns:
                res["df_mito"].insert(0, "Select", True)
            res["df_mito"]["Select"] = res["df_mito"]["Select"].astype(bool)

            col_sel1, col_sel2, col_info = st.columns([1, 1, 2])

            with col_sel1:
                if st.button(
                    "✅ Select All", key="btn_sel_all", use_container_width=True
                ):
                    res["df_mito"]["Select"] = True
                    st.session_state["editor_key"] += 1
                    st.session_state.pop("cached_fasta", None)
                    st.session_state.pop("cached_gbk", None)
                    st.rerun()

            with col_sel2:
                if st.button(
                    "❌ Clear Selection",
                    key="btn_clear_sel",
                    use_container_width=True,
                ):
                    res["df_mito"]["Select"] = False
                    st.session_state["editor_key"] += 1
                    st.session_state.pop("cached_fasta", None)
                    st.session_state.pop("cached_gbk", None)
                    st.rerun()

            edited_df = st.data_editor(
                res["df_mito"],
                column_config={
                    "Select": st.column_config.CheckboxColumn(
                        "Select", help="Check to include in download", default=True
                    ),
                    "NCBI Link": st.column_config.LinkColumn("NCBI Link"),
                },
                disabled=[c for c in res["df_mito"].columns if c != "Select"],
                use_container_width=True,
                hide_index=True,
                key=f"mito_editor_{st.session_state['editor_key']}",
            )

            res["df_mito"] = edited_df

            selected_df = edited_df[edited_df["Select"] == True]
            selected_count = len(selected_df)
            total_count = len(edited_df)

            with col_info:
                st.info(
                    f"📌 Selected **{selected_count}** of **{total_count}** sequence(s)."
                )

            st.markdown("#### 📥 Download Selected Mitogenome Data")

            if selected_count > 0:
                # RefSeq (NC_) duplicate check
                is_nc_dup_mask, dup_count = get_nc_duplicates_info(selected_df)

                if dup_count > 0:
                    st.warning(
                        f"⚠️ **Note:** **{dup_count}** RefSeq sequence(s) (`NC_`) already have an equivalent GenBank record for the same species."
                    )
                    include_nc_dup = st.checkbox(
                        "Include the duplicated RefSeq (`NC_`) sequences in the download",
                        value=False,
                        help="If unchecked, NC_ accessions are left out for species that already have a regular GenBank accession.",
                        key="chk_include_nc_dup",
                    )
                else:
                    include_nc_dup = True

                # Filter the table according to the user choice
                if not include_nc_dup:
                    download_df = selected_df[~is_nc_dup_mask]
                else:
                    download_df = selected_df

                final_count = len(download_df)
                accessions = download_df["Accession"].dropna().tolist()

                # Clear the cache when the accession list changed
                if (
                    st.session_state.get("cached_fasta_accs") != accessions
                    and "cached_fasta" in st.session_state
                ):
                    del st.session_state["cached_fasta"]
                    del st.session_state["cached_fasta_accs"]

                if (
                    st.session_state.get("cached_gbk_accs") != accessions
                    and "cached_gbk" in st.session_state
                ):
                    del st.session_state["cached_gbk"]
                    del st.session_state["cached_gbk_accs"]

                col_dl1, col_dl2, col_dl3 = st.columns(3)

                with col_dl1:
                    df_excel_export = download_df.drop(
                        columns=["Select"], errors="ignore"
                    )
                    st.download_button(
                        label=f"📊 Download Table ({final_count}) (.xlsx)",
                        data=to_excel(df_excel_export),
                        file_name=f"{cur_taxon}_mitogenomes_selected.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        key="btn_dl_mito_excel", on_click="ignore"
                    )

                with col_dl2:
                    if st.button(
                        f"⚙️ Prepare Multi-FASTA ({final_count})",
                        use_container_width=True,
                        key="btn_prep_fasta",
                    ):
                        with st.spinner(
                            f"Fetching FASTA data for {final_count} sequence(s)..."
                        ):
                            st.session_state["cached_fasta"] = fetch_sequences(
                                accessions, rettype="fasta"
                            )
                            st.session_state["cached_fasta_accs"] = accessions

                    if "cached_fasta" in st.session_state:
                        st.download_button(
                            label="🧬 Download Multi-FASTA (.fasta)",
                            data=st.session_state["cached_fasta"],
                            file_name=f"{cur_taxon}_mitogenomes_selected.fasta",
                            mime="text/plain",
                            use_container_width=True,
                            key="btn_dl_fasta", on_click="ignore"
                        )

                with col_dl3:
                    if st.button(
                        f"⚙️ Prepare Multi-GBK ({final_count})",
                        use_container_width=True,
                        key="btn_prep_gbk",
                    ):
                        with st.spinner(
                            f"Fetching GenBank data for {final_count} sequence(s)..."
                        ):
                            st.session_state["cached_gbk"] = fetch_sequences(
                                accessions, rettype="gb"
                            )
                            st.session_state["cached_gbk_accs"] = accessions

                    if "cached_gbk" in st.session_state:
                        st.download_button(
                            label="📄 Download Multi-GBK (.gbk)",
                            data=st.session_state["cached_gbk"],
                            file_name=f"{cur_taxon}_mitogenomes_selected.gbk",
                            mime="text/plain",
                            use_container_width=True,
                            key="btn_dl_gbk", on_click="ignore"
                        )
                        if st.button("📁 Add to workspace", use_container_width=True, key="btn_ws_gbk"):
                            n = len(workspace.add_text(st.session_state["cached_gbk"], cur_taxon, "NCBI"))
                            st.session_state["ms_ws_msg"] = f"{n} genome(s) added to the workspace."
                            st.rerun()
                        if st.session_state.get("ms_ws_msg"):
                            st.success(st.session_state.pop("ms_ws_msg"))
            else:
                st.warning(
                    "⚠️ No sequences selected. Please check at least one box in the table above to download."
                )
        else:
            st.info(
                "No mitochondrial genomes found in Nucleotide for this taxon matching the minimum length."
            )

        # ----------------------------------------------------
        # 3. SRA without Mitogenome Table
        # ----------------------------------------------------
        st.markdown("---")
        st.subheader(
            "⚠️ 3. SRA Records for Species WITHOUT Complete Mitogenome in GenBank"
        )
        if not df_no_mito.empty:
            st.warning(
                f"Found **{len(df_no_mito)}** SRA record(s) belonging to species without a complete mitogenome (≥ {res['min_length']:,} bp) in GenBank."
            )
            st.dataframe(
                df_no_mito,
                column_config={
                    "NCBI Link": st.column_config.LinkColumn("NCBI Link")
                },
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                label="📥 Download Filtered Table (.xlsx)",
                data=to_excel(df_no_mito),
                file_name=f"{cur_taxon}_sra_without_mitogenome.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="btn_dl_no_mito", on_click="ignore"
            )
        else:
            if not df_sra.empty:
                st.success(
                    "All species found in the SRA search already have complete mitogenomes deposited in GenBank matching the criteria."
                )
            else:
                st.info("No SRA data available for comparison.")


if __name__ == "__main__":
    main()
