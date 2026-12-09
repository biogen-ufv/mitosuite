import io
import os
import re
import tempfile
from io import StringIO

from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature
import numpy as np
import streamlit as st

from common import workspace
from common.genes import DEFAULT_CLASS_COLORS, cds_class_name, feature_name, infer_leu_ser_anticodons
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes

try:
    from pycirclize import Circos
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


def compute_spacers(feature_lists, genome_len, min_len=1):
    """Intergenic regions (on either strand) not covered by any annotated feature."""
    intervals = []
    for feats in feature_lists:
        for f in feats:
            parts = getattr(f.location, "parts", None) or [f.location]
            for part in parts:
                a, b = int(part.start), int(part.end)
                a, b = max(0, min(a, genome_len)), max(0, min(b, genome_len))
                if b > a:
                    intervals.append((a, b))
    intervals.sort()
    spacers, pos = [], 0
    for a, b in intervals:
        if a - pos >= min_len:
            spacers.append((pos, a))
        pos = max(pos, b)
    if genome_len - pos >= min_len:
        spacers.append((pos, genome_len))
    return [SeqFeature(location=FeatureLocation(a, b, strand=1), type="spacer",
                       qualifiers={"note": ["intergenic spacer"]}) for a, b in spacers]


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
        with st.expander("🎨 Color Scheme", expanded=False):
            st.markdown("**Genes**")
            cc = st.columns(5)
            color_cox = cc[0].color_picker("Cytochrome c oxidase (COX)", DEFAULT_CLASS_COLORS["COX"], key="g_ccox")
            color_cytb = cc[1].color_picker("Cytochrome b (CYTB)", DEFAULT_CLASS_COLORS["CYTB"], key="g_ccytb")
            color_atp = cc[2].color_picker("ATP synthase (ATP)", DEFAULT_CLASS_COLORS["ATP"], key="g_catp")
            color_nd = cc[3].color_picker("NADH dehydrogenase (ND)", DEFAULT_CLASS_COLORS["ND"], key="g_cnd")
            color_cds_other = cc[4].color_picker("Other CDS", DEFAULT_CLASS_COLORS["CDS"], key="g_ccds")
            cc2 = st.columns(5)
            color_rrna = cc2[0].color_picker("rRNA", DEFAULT_CLASS_COLORS["RRNA"], key="g_crrna2")
            color_trna = cc2[1].color_picker("tRNA", DEFAULT_CLASS_COLORS["TRNA"], key="g_ctrna2")
            color_dloop = cc2[2].color_picker("D-loop / OL / Control", DEFAULT_CLASS_COLORS["DLOOP"], key="g_cdloop2")
            color_spacer = cc2[3].color_picker("Intergenic spacers", DEFAULT_CLASS_COLORS["SPACER"], key="g_cspacer")
            show_spacers = cc2[4].checkbox("Show spacers", value=True, key="g_show_spacers")

            st.markdown("**GC tracks**")
            col_gc6, col_gc7, col_gc8, col_gc9 = st.columns(4)
            with col_gc6:
                color_gc_pos = st.color_picker("GC Content (+)", "#000000", key="g_gc_p")
            with col_gc7:
                color_gc_neg = st.color_picker("GC Content (-)", "#808080", key="g_gc_n")
            with col_gc8:
                color_skew_pos = st.color_picker("GC Skew (+)", "#808000", key="g_sk_p")
            with col_gc9:
                color_skew_neg = st.color_picker("GC Skew (-)", "#800080", key="g_sk_n")

        class_colors = {
            "COX": color_cox, "CYTB": color_cytb, "ATP": color_atp, "ND": color_nd, "CDS": color_cds_other,
            "RRNA": color_rrna, "TRNA": color_trna, "DLOOP": color_dloop, "SPACER": color_spacer,
        }

        if not PYCIRCLIZE_AVAILABLE:
            st.error("The `pycirclize` library is not installed in the Python environment.")
            return

        with st.expander("⚙️ pyCirclize Settings", expanded=False):
            col_c1, col_c2, col_c3 = st.columns(3)
            with col_c1:
                st.markdown("**📐 Layout & Scale**")
                pyc_start_angle = st.slider("Start Angle", 0, 360, 0, step=15, key="pyc_sa")
                pyc_fwd_center = st.slider("Forward Strand Radius (+)", 50.0, 100.0, 90.0, step=0.5, key="pyc_fc")
                pyc_rev_center = st.slider("Reverse Strand Radius (-)", 50.0, 100.0, 80.0, step=0.5, key="pyc_rc")
                pyc_plotstyle = st.selectbox("Gene Style", ["arrow", "box"], index=0, key="pyc_ps")
                pyc_gene_height = st.slider("Gene Feature Thickness", 2.0, 20.0, 15.0, step=0.5, key="pyc_gh")
                pyc_alpha = st.slider("Feature Opacity", 0.1, 1.0, 1.0, step=0.1, key="pyc_al")
                pyc_lw = st.slider("Border Thickness (lw)", 0.0, 2.0, 0.7, step=0.1, key="pyc_lw")
                pyc_fig_size = st.slider("Image Size (inches)", 4, 25, 10, step=1, key="pyc_fs")
                pyc_dpi = st.select_slider("DPI Resolution (PNG)", options=[150, 300, 600, 1200], value=PUBLICATION_DPI, key="pyc_dpi")

            with col_c2:
                st.markdown("**🏷️ Labels & Ticks**")
                pyc_tick_interval = st.number_input("Tick Interval (bp)", 100, 500000, 1000, 500, key="pyc_ti")
                pyc_tick_r = st.slider("Tick Radius (r)", 10, 100, 65, step=1, key="pyc_tr")
                pyc_tick_label_size = st.slider("Tick Font Size", 4, 20, 8, step=1, key="pyc_tls")
                pyc_center_font_size = st.slider("Center Text Font Size", 4, 24, 10, step=1, key="pyc_cfs")
                pyc_label_margin = st.slider("Scale Offset", 1, 10, 2, step=1, key="pyc_lm")
                show_feature_labels = st.checkbox("Display Feature Labels", value=True, key="pyc_sfl")
                ignore_hypothetical = st.checkbox("Hide Hypothetical", value=True, key="pyc_ih")
                pyc_label_r_offset = st.slider("Label Radius Offset (r)", 95, 150, 100, step=1, key="pyc_lro")
                pyc_feature_label_size = st.slider("Label Font Size", 4, 20, 7, step=1, key="pyc_fls")
                pyc_max_label_length = st.slider("Truncate Name At", 10, 60, 20, step=5, key="pyc_mll")

            with col_c3:
                st.markdown("**📊 GC Content & GC Skew**")
                show_gc_content = st.checkbox("Display GC Content", value=True, key="pyc_gc")
                pyc_gc_r = st.slider("GC Content Radius Range", 5, 100, (50, 60), step=1, key="pyc_gcr")
                show_gc_skew = st.checkbox("Display GC Skew", value=True, key="pyc_skew")
                pyc_skew_r = st.slider("GC Skew Radius Range", 5, 100, (39, 49), step=1, key="pyc_skr")

        temp_files_to_clean = []
        parsed_objects = []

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
                        infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say

                        with tempfile.NamedTemporaryFile(delete=False, suffix=".gbk", mode="w", encoding="utf-8") as tmp_fix:
                            SeqIO.write(rec, tmp_fix, "genbank")
                            tmp_fix_path = tmp_fix.name
                        temp_files_to_clean.append(tmp_fix_path)

                        gbk_obj = PyCirclizeGenbank(tmp_fix_path)
                        parsed_objects.append((species_display_name, gbk_obj))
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
                if selected_option == "All Sequences":
                    targets_to_render = parsed_objects
                else:
                    selected_idx = seq_options.index(selected_option) - 1
                    targets_to_render = [parsed_objects[selected_idx]]

                st.info(f"Rendering **{len(targets_to_render)}** circular plot(s)...")

                for idx, (species_name, gbk) in enumerate(targets_to_render):
                    st.markdown(f"### 🧬 Sequence {idx+1}: **{species_name}** ({gbk.genome_length:,} bp)")

                    try:
                        circos = Circos(sectors={gbk.name: gbk.genome_length}, start=pyc_start_angle)
                        sector = circos.get_sector(gbk.name)

                        gc_str = ""
                        try:
                            _, gc_arr = gbk.calc_gc_content()
                            if len(gc_arr) > 0:
                                mean_gc = np.mean(gc_arr)
                                if mean_gc <= 1.0:
                                    mean_gc *= 100.0
                                gc_str = f"\nGC: {mean_gc:.2f}%"
                        except Exception:
                            pass

                        # Format species name in italics using Matplotlib mathtext
                        formatted_species = species_name.replace(" ", r"\ ")
                        italic_species_name = f"$\\mathit{{{formatted_species}}}$"
                        center_text = f"{italic_species_name}\n{gbk.genome_length:,} bp{gc_str}"

                        # Position center text at exact circular origin (r=0) with center alignment
                        sector.text(
                            center_text,
                            r=0,
                            size=pyc_center_font_size,
                            ha="center",
                            va="center",
                            linespacing=1.2,
                        )

                        fwd_center = pyc_fwd_center
                        rev_center = pyc_rev_center
                        half_h = pyc_gene_height / 2.0

                        # Features per strand, split into coloured classes
                        def strand_groups(strand):
                            cds = extract_clean_features(gbk, "CDS", strand=strand)
                            groups = {k: [] for k in ("COX", "CYTB", "ATP", "ND", "CDS")}
                            for f in cds:
                                groups[cds_class(f)].append(f)
                            groups["TRNA"] = extract_clean_features(gbk, "tRNA", strand=strand)
                            groups["RRNA"] = extract_clean_features(gbk, "rRNA", strand=strand)
                            groups["DLOOP"] = extract_clean_features(gbk, "DLOOP", strand=strand)
                            return groups

                        fwd_groups = strand_groups(1)
                        rev_groups = strand_groups(-1)

                        spacers = []
                        if show_spacers:
                            spacers = compute_spacers(
                                list(fwd_groups.values()) + list(rev_groups.values()), gbk.genome_length
                            )

                        # TRACK 1: FORWARD (+) and TRACK 2: REVERSE (-)
                        fwd_track = sector.add_track((fwd_center - half_h, fwd_center + half_h))
                        rev_track = sector.add_track((rev_center - half_h, rev_center + half_h))
                        for track, groups in ((fwd_track, fwd_groups), (rev_track, rev_groups)):
                            if spacers:  # non-coding gaps, drawn under the genes on both strands
                                track.genomic_features(spacers, fc=class_colors["SPACER"], ec=class_colors["SPACER"],
                                                       lw=0, plotstyle="box", alpha=pyc_alpha)
                            for cls, feats in groups.items():
                                if feats:
                                    track.genomic_features(feats, fc=class_colors[cls], ec="#111111", lw=pyc_lw,
                                                           plotstyle=pyc_plotstyle, alpha=pyc_alpha)

                        # TRACK 3: LABELS & CONNECTOR LINES
                        if show_feature_labels:
                            feature_groups = (
                                [(feats, class_colors[cls], fwd_center + half_h) for cls, feats in fwd_groups.items()]
                                + [(feats, class_colors[cls], rev_center + half_h) for cls, feats in rev_groups.items()]
                            )

                            for feat_list, feat_color, line_start_r in feature_groups:
                                for f in feat_list:
                                    try:
                                        label_name = get_feature_label_text(f)
                                        if not label_name:
                                            continue
                                        if ignore_hypothetical and "hypothetical" in label_name.lower():
                                            continue
                                        if len(label_name) > pyc_max_label_length and label_name != "OL":
                                            label_name = label_name[:pyc_max_label_length] + "…"

                                        mid_pos = float(f.location.start + f.location.end) / 2.0
                                        mid_pos = max(0.0, min(mid_pos, float(gbk.genome_length)))

                                        if pyc_label_r_offset > line_start_r:
                                            sector.line(
                                                r=(line_start_r, pyc_label_r_offset - 1),
                                                start=mid_pos,
                                                end=mid_pos,
                                                color=feat_color,
                                                lw=0.5,
                                            )

                                        sector.text(
                                            label_name,
                                            x=mid_pos,
                                            r=pyc_label_r_offset,
                                            size=pyc_feature_label_size,
                                            orientation="vertical",
                                            color=feat_color,
                                        )
                                    except Exception:
                                        continue

                        # TRACK 4: GC CONTENT
                        if show_gc_content:
                            try:
                                pos_list, gc_contents = gbk.calc_gc_content()
                                genome_gc = (
                                    gbk.calc_genome_gc_content()
                                    if hasattr(gbk, "calc_genome_gc_content")
                                    else np.mean(gc_contents)
                                )
                                norm_gc = gc_contents - genome_gc
                                pos_gc = np.where(norm_gc > 0, norm_gc, 0)
                                neg_gc = np.where(norm_gc < 0, norm_gc, 0)

                                abs_max = max(np.abs(norm_gc)) if len(norm_gc) > 0 else 1.0
                                vmin, vmax = -abs_max, abs_max

                                gc_track = sector.add_track(pyc_gc_r)
                                gc_track.fill_between(pos_list, pos_gc, 0, vmin=vmin, vmax=vmax, color=color_gc_pos)
                                gc_track.fill_between(pos_list, neg_gc, 0, vmin=vmin, vmax=vmax, color=color_gc_neg)
                            except Exception:
                                pass

                        # TRACK 5: GC SKEW
                        if show_gc_skew:
                            try:
                                pos_list, gc_skews = gbk.calc_gc_skew()
                                pos_skew = np.where(gc_skews > 0, gc_skews, 0)
                                neg_skew = np.where(gc_skews < 0, gc_skews, 0)

                                abs_max = max(np.abs(gc_skews)) if len(gc_skews) > 0 else 1.0
                                vmin, vmax = -abs_max, abs_max

                                skew_track = sector.add_track(pyc_skew_r)
                                skew_track.fill_between(pos_list, pos_skew, 0, vmin=vmin, vmax=vmax, color=color_skew_pos)
                                skew_track.fill_between(pos_list, neg_skew, 0, vmin=vmin, vmax=vmax, color=color_skew_neg)
                            except Exception:
                                pass

                        # TICKS
                        ticks_track = sector.add_track((pyc_tick_r, pyc_tick_r))
                        ticks_track.xticks_by_interval(
                            interval=pyc_tick_interval,
                            label_size=pyc_tick_label_size,
                            label_margin=pyc_label_margin,
                        )

                        fig = circos.plotfig()
                        fig.set_size_inches(pyc_fig_size, pyc_fig_size)
                        fig.set_dpi(PREVIEW_DPI)

                        buf_png = fig_to_bytes(fig, "png", dpi=pyc_dpi)
                        buf_svg = fig_to_bytes(fig, "svg")

                        st.pyplot(fig, clear_figure=True)

                        c_btn1, c_btn2 = st.columns(2)
                        with c_btn1:
                            st.download_button(
                                f"📥 Download PNG ({pyc_dpi} DPI)",
                                data=buf_png,
                                file_name=f"{species_name}_map.png",
                                mime="image/png",
                                key=f"dl_png_{idx}", on_click="ignore"
                            )
                        with c_btn2:
                            st.download_button(
                                "📥 Download SVG",
                                data=buf_svg,
                                file_name=f"{species_name}_map.svg",
                                mime="image/svg+xml",
                                key=f"dl_svg_{idx}", on_click="ignore"
                            )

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
