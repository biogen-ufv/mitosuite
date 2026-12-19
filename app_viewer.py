import os
import tempfile
from io import StringIO

from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature
import streamlit as st

from common import files as common_files
from common import workspace
from common.genes import (apply_trna_identity, cds_class_name, feature_name,
                          infer_leu_ser_anticodons, record_genetic_code, trna_identity_check)
from ringmap import maps, viewer_ui
from smaug.parsers import load_genomes_from_text

try:
    from pycirclize.parser import Genbank as PyCirclizeGenbank
    from pycirclize.parser import Gff as PyCirclizeGff

    PYCIRCLIZE_AVAILABLE = True
except ImportError:
    PYCIRCLIZE_AVAILABLE = False


def resolve_species_name(rec, default_name):
    """Determines the display name of the species based on the 'organism' annotation."""
    organism = (
        rec.annotations.get("organism", "").strip()
        if hasattr(rec, "annotations")
        else ""
    )

    if not organism or "." in organism:
        raw_name = rec.id if (hasattr(rec, "id") and rec.id) else default_name
    else:
        raw_name = organism

    return raw_name.replace("_", " ")


def get_feature_label_text(f):
    """Extracts the best available display label from a feature and standardizes terms like 'origin of light strand' to 'OL'."""
    if getattr(f, "location", None) is None:
        return ""
    gene = f.qualifiers.get("gene", [""])[0]
    product = f.qualifiers.get("product", [""])[0]
    locus = f.qualifiers.get("locus_tag", [""])[0]
    note = f.qualifiers.get("note", [""])[0]

    label = gene if gene else (product if product else (locus if locus else note))
    label = label.strip()

    # Combine metadata to detect 'origin of light strand' variations and convert to 'OL'
    combined_info = f"{label} {' '.join(f.qualifiers.get('note', []))} {' '.join(f.qualifiers.get('product', []))}".lower()
    ol_patterns = ["origin of light", "origin of l-strand", "origin of l strand", "light strand origin", "l-strand origin"]

    if any(pattern in combined_info for pattern in ol_patterns):
        return "OL"

    # Standardize nomenclature (CO1/COI/cox1/"cytochrome c oxidase subunit I" -> COX1, nad1 -> ND1,
    # 12S ribosomal RNA -> rrnS, tRNA-Leu (UUR) -> trnL2, D-loop/control region -> CR, ...)
    try:
        std = feature_name(f)
    except Exception:
        std = ""
    return std or label


def cds_class(f):
    """Gene class of a protein-coding feature from its standardized name."""
    try:
        name = feature_name(f) or get_feature_label_text(f) or ""
    except Exception:
        name = ""
    return cds_class_name(name)


def extract_clean_features(gbk_obj, category, strand):
    """Safely extracts distinct features per category, sanitizing coordinates within genome bounds."""
    all_feats = []
    if hasattr(gbk_obj, "records") and gbk_obj.records:
        for r in gbk_obj.records:
            all_feats.extend(getattr(r, "features", []))
    elif hasattr(gbk_obj, "record") and gbk_obj.record:
        all_feats.extend(getattr(gbk_obj.record, "features", []))
    elif hasattr(gbk_obj, "features"):
        all_feats.extend(getattr(gbk_obj, "features", []))

    genome_len = getattr(gbk_obj, "genome_length", 1000000)

    cds_feats = [f for f in all_feats if f.type.lower() == "cds"]
    trna_feats = [f for f in all_feats if f.type.lower() == "trna"]
    rrna_feats = [f for f in all_feats if f.type.lower() == "rrna"]
    gene_feats = [f for f in all_feats if f.type.lower() == "gene"]
    mrna_feats = [f for f in all_feats if f.type.lower() == "mrna"]

    if category == "CDS":
        if cds_feats:
            candidate_pool = cds_feats
        elif mrna_feats:
            candidate_pool = mrna_feats
        elif gene_feats:
            candidate_pool = gene_feats
        else:
            candidate_pool = []
    elif category == "tRNA":
        candidate_pool = trna_feats
    elif category == "rRNA":
        candidate_pool = rrna_feats
    elif category == "DLOOP":
        candidate_pool = []
        dloop_keys = ["d_loop", "d-loop", "control_region", "regulatory", "rep_origin", "at_rich_region"]
        for f in all_feats:
            ftype = f.type.lower()
            if ftype in dloop_keys:
                candidate_pool.append(f)
            elif ftype in ["misc_feature", "region"]:
                prod = "".join(f.qualifiers.get("product", [])).lower()
                note = "".join(f.qualifiers.get("note", [])).lower()
                gene = "".join(f.qualifiers.get("gene", [])).lower()
                if any(k in prod or k in note or k in gene for k in ["d-loop", "d_loop", "control region", "at-rich", "origin of light"]):
                    candidate_pool.append(f)
    else:
        candidate_pool = []

    filtered = []
    seen_locations = set()

    for f in candidate_pool:
        if getattr(f, "location", None) is None:
            continue

        raw_start = int(f.location.start)
        raw_end = int(f.location.end)

        # Discard elements fully outside genome boundaries
        if raw_start >= genome_len or raw_end <= 0:
            continue

        # Sanitize and bound coordinates to [0, genome_len]
        clean_start = max(0, min(raw_start, genome_len - 1))
        clean_end = max(clean_start + 1, min(raw_end, genome_len))

        # If feature required adjustment, recreate object with valid coordinates
        if clean_start != raw_start or clean_end != raw_end:
            f = SeqFeature(
                location=FeatureLocation(clean_start, clean_end, strand=getattr(f.location, "strand", 1)),
                type=f.type,
                qualifiers=getattr(f, "qualifiers", {})
            )

        f_len = abs(clean_end - clean_start)
        if genome_len > 0 and f_len >= 0.85 * genome_len:
            continue

        f_strand = getattr(f.location, "strand", 1)
        if f_strand is None or f_strand == 0:
            f_strand = 1

        match_strand = (strand == 1 and f_strand != -1) or (strand == -1 and f_strand == -1)
        if not match_strand:
            continue

        loc_key = (clean_start, clean_end, f_strand)
        if loc_key in seen_locations:
            continue

        seen_locations.add(loc_key)
        filtered.append(f)

    return filtered


def gff_groups(gbk, strand: int) -> dict:
    """Gene groups of one strand read with pyCirclize: GFF files, and records the shared reading cannot parse."""
    groups = {k: [] for k in ("COX", "CYTB", "ATP", "ND", "CDS")}
    for f in extract_clean_features(gbk, "CDS", strand=strand):
        groups[cds_class(f)].append(f)
    groups["TRNA"] = extract_clean_features(gbk, "tRNA", strand=strand)
    groups["RRNA"] = extract_clean_features(gbk, "rRNA", strand=strand)
    groups["DLOOP"] = extract_clean_features(gbk, "DLOOP", strand=strand)
    return groups


def shared_reading(gb_text: str):
    """The GenBank reading of every map style (smaug.parsers), with MitoSuite's canonical gene names
    (common.genes.feature_name: COX1, ND4L, rrnS/rrnL, trnL1/trnL2 and trnS1/trnS2 by the codon family read,
    CR), so a gene has the same name whatever the record's convention (HGNC TRNL1/RNR1, "12S rRNA",
    "tRNA-Leu (UUR)") and in every module (Gene Order, Basic Stats)."""
    from types import SimpleNamespace

    from common.genes import LEU_SER
    from ringmap.genes import ALL_GENES

    genome = load_genomes_from_text(gb_text, filename="record.gb")[0]
    for feat in genome.features:
        shim = SimpleNamespace(type=feat.feature_type,
                               qualifiers={k: [v] for k, v in (feat.qualifiers or {}).items()})
        try:
            name = feature_name(shim)
        except Exception:
            continue
        if name in ALL_GENES or name in LEU_SER or name == "CR":
            feat.name = name
    return genome


def render_genome_viewer():
    """Main rendering function to be imported into larger Streamlit applications."""
    st.title("🧬 Circular Genome Viewer (pyCirclize)")
    st.markdown("""
    This application allows you to load GenBank (`.gbk`, `.gb`, `.gbff`) and GFF (`.gff`, `.gff3`) files.
    Each sequence/species is rendered individually with properly formatted names and options to download in **PNG** and **SVG**.
    """)

    uploaded_files = workspace.uploader(
        "📂 Upload GenBank or GFF file(s) (.gbk, .gb, .gbff, .gff, .gff3)",
        type=["gbk", "gb", "gbff", "gff", "gff3"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        sc1, sc2 = st.columns([3, 1])
        map_style = sc1.radio("Map style", viewer_ui.MAP_STYLES, horizontal=True, key="vw_style",
                              format_func=maps.LABELS.get,
                              help="Arrow / Box: pyCirclize maps with genes as arrows or boxes. Dual-ring: genes on "
                                   "two strand rings with callout labels and a GC profile (GenBank records).")
        show_legend = sc2.checkbox("Show legend", value=True, key="vw_legend")
        if map_style != maps.DUAL and not PYCIRCLIZE_AVAILABLE:
            st.error("The `pycirclize` library is not installed in the Python environment.")
            return
        opts = viewer_ui.settings(map_style, show_legend)

        fix_trna = st.checkbox(
            "Check tRNA identities against the anticodon (ARAGORN)", value=True, key="vw_fix_trna",
            help="A tRNA whose name disagrees with the anticodon read in its own sequence (e.g. a file where "
                 "tRNA-Trp was saved as tRNA-Thr) is shown with the identity read from the sequence, and listed.")
        temp_files_to_clean = []
        parsed_objects = []
        gb_texts = []          # GenBank text of each parsed object (None for GFF), for the Dual-ring style
        shared_recs = []       # the shared GenBank reading (smaug.parsers) of each object, None for GFF

        for file in uploaded_files:
            file_name = file.name.lower()
            file_bytes = file.getvalue()

            is_gff = file_name.endswith((".gff", ".gff3"))
            if is_gff:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".gff", mode="wb") as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                temp_files_to_clean.append(tmp_path)
                try:
                    gff_obj = PyCirclizeGff(tmp_path)
                    species_display_name = file.name.replace("_", " ")
                    parsed_objects.append((species_display_name, gff_obj))
                    gb_texts.append(None)
                    shared_recs.append(None)
                except Exception as e:
                    st.warning(f"Failed to process {file.name} as GFF: {e}")
            else:
                try:
                    content_text = file_bytes.decode("utf-8", errors="ignore")
                    records = list(SeqIO.parse(StringIO(content_text), "genbank"))

                    if not records:
                        st.warning(f"No valid GenBank records found in {file.name}")
                        continue

                    for rec in records:
                        species_display_name = resolve_species_name(rec, file.name)

                        if "molecule_type" not in rec.annotations:
                            rec.annotations["molecule_type"] = "DNA"

                        rec.features = [f for f in rec.features if getattr(f, "location", None) is not None]
                        gcode = record_genetic_code(rec)
                        if fix_trna:
                            wrong = trna_identity_check(rec, gcode)
                            if wrong:
                                st.warning(
                                    f"**{species_display_name}**: {len(wrong)} tRNA name(s) in the file disagree with "
                                    "the anticodon read in the sequence; the map shows the identity from the sequence. "
                                    "Fix the file (e.g. re-run Uniformization) to keep it consistent.")
                                st.dataframe(
                                    [{"position": w["position"], "strand": w["strand"], "in the file": w["name"],
                                      "from the sequence": w["read"], "anticodon": w["anticodon"].upper()}
                                     for w in wrong], hide_index=True, use_container_width=True)
                                for w in wrong:
                                    apply_trna_identity(w)
                        infer_leu_ser_anticodons(rec, gcode)   # trnL1/L2, trnS1/S2 when the file does not say

                        gb_buf = StringIO()
                        SeqIO.write(rec, gb_buf, "genbank")
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".gbk", mode="w", encoding="utf-8") as tmp_fix:
                            tmp_fix.write(gb_buf.getvalue())
                            tmp_fix_path = tmp_fix.name
                        temp_files_to_clean.append(tmp_fix_path)

                        gbk_obj = PyCirclizeGenbank(tmp_fix_path)
                        parsed_objects.append((species_display_name, gbk_obj))
                        gb_texts.append(gb_buf.getvalue())
                        try:
                            shared_recs.append(shared_reading(gb_buf.getvalue()))
                        except Exception:
                            shared_recs.append(None)    # the pyCirclize reading is used for this record
                except Exception as e:
                    st.warning(f"Error reading GenBank records from {file.name}: {e}")

        if not parsed_objects:
            st.error("No valid sequences were found in the provided files.")
        else:
            st.markdown("---")
            col_sel1, col_sel2 = st.columns([2, 1])
            with col_sel1:
                seq_options = ["All Sequences"] + [f"{display_name} ({obj.genome_length:,} bp)" for display_name, obj in parsed_objects]
                selected_option = st.selectbox("🎯 Select Sequence:", seq_options)

            if st.button("🚀 Generate Genomic Map(s)", key="btn_pyc"):
                st.session_state["gen_pyc"] = True

            if st.session_state.get("gen_pyc", False):
                entries = [(n, o, t, r) for (n, o), t, r in zip(parsed_objects, gb_texts, shared_recs)]
                if selected_option == "All Sequences":
                    targets_to_render = entries
                else:
                    selected_idx = seq_options.index(selected_option) - 1
                    targets_to_render = [entries[selected_idx]]

                st.info(f"Rendering **{len(targets_to_render)}** circular plot(s)...")

                for idx, (species_name, gbk, gb_text, shared_rec) in enumerate(targets_to_render):
                    st.markdown(f"### 🧬 Sequence {idx+1}: **{species_name}** ({gbk.genome_length:,} bp)")
                    stem = common_files.safe_filename(species_name.replace(" ", "_"), "map") + "_map"
                    try:
                        if shared_rec is not None and shared_rec.features:
                            viewer_ui.show(opts, species_name, f"dl_map_{idx}", stem, gb_text, genome=shared_rec,
                                           source=gbk)
                        elif map_style == maps.DUAL:
                            st.warning("The Dual-ring style needs a GenBank record (annotation and sequence): GFF "
                                       "files are drawn in the Arrow or Box style only.")
                        else:
                            groups = {s: gff_groups(gbk, s) for s in (1, -1)}
                            viewer_ui.show(opts, species_name, f"dl_map_{idx}", stem, gb_text or f"gff|{groups!r}",
                                           source=gbk, groups_of=groups.get, label=get_feature_label_text)
                    except Exception as err:
                        st.error(f"Error rendering plot for {species_name}: {err}")

        for t_path in temp_files_to_clean:
            if os.path.exists(t_path):
                try:
                    os.remove(t_path)
                except Exception:
                    pass


if __name__ == "__main__":
    st.set_page_config(page_title="Circular Genome Viewer", layout="wide")
    render_genome_viewer()
