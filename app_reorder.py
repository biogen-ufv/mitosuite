import io
import os
import streamlit as st
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.SeqFeature import SeqFeature, FeatureLocation, CompoundLocation

from common.genes import canonical, feature_name

def format_feature_label(idx, feature):
    feat_type = feature.type
    qualifiers = feature.qualifiers

    name = (
        qualifiers.get("gene", [None])[0] or
        qualifiers.get("locus_tag", [None])[0] or
        qualifiers.get("product", [None])[0] or
        qualifiers.get("note", [None])[0] or
        f"Feature_{idx}"
    )

    start = int(feature.location.start) + 1
    end = int(feature.location.end)
    strand = "+" if feature.location.strand == 1 else "-"

    return f"[{idx}] {feat_type} | {name} | Pos: {start}..{end} ({strand})"

def feature_start(feature, seq_len):
    """0-based first position of a feature on the circle. A feature across the origin, such as
    join(3961..4000,1..30), starts before the origin (3960), not at the smallest coordinate (0)."""
    parts = sorted((int(p.start), int(p.end)) for p in feature.location.parts)
    if len(parts) < 2 or parts[0][0] != 0 or parts[-1][1] != seq_len:
        return parts[0][0]
    # the piece after the widest gap between pieces (exons of a spliced gene stay together)
    gap, start = max((b[0] - a[1], b[0]) for a, b in zip(parts, parts[1:]))
    return start if gap > 0 else 0

def rotate_gbk(record, shift_pos):
    seq_len = len(record.seq)
    if shift_pos == 0:
        return record

    new_seq = record.seq[shift_pos:] + record.seq[:shift_pos]
    new_features = []
    source_feature = None

    for feat in record.features:
        if feat.type == "source":
            source_feature = SeqFeature(
                location=FeatureLocation(0, seq_len),
                type="source",
                qualifiers=feat.qualifiers
            )
            continue

        parts = feat.location.parts if hasattr(feat.location, 'parts') else [feat.location]
        new_parts = []

        for part in parts:
            s = int(part.start)
            e = int(part.end)
            strand = part.strand

            if s >= shift_pos:
                ns, ne = s - shift_pos, e - shift_pos
                new_parts.append(FeatureLocation(ns, ne, strand=strand))
            elif e <= shift_pos:
                ns, ne = s - shift_pos + seq_len, e - shift_pos + seq_len
                new_parts.append(FeatureLocation(ns, ne, strand=strand))
            else:
                p_end = FeatureLocation(s - shift_pos + seq_len, seq_len, strand=strand)
                p_start = FeatureLocation(0, e - shift_pos, strand=strand)
                # parts in biological (5'->3') order: on the minus strand the feature starts
                # at its highest coordinate, i.e. in the piece that now begins the sequence
                new_parts.extend([p_start, p_end] if strand == -1 else [p_end, p_start])

        # pieces that were split only by the old origin are one again: join(1..40,41..70) -> 1..70
        seam, joined = seq_len - shift_pos, []
        for part in new_parts:
            last = joined[-1] if joined else None
            if last is not None and last.strand == part.strand and seam == (
                    int(last.start) if part.strand == -1 else int(last.end)) == (
                    int(part.end) if part.strand == -1 else int(part.start)):
                joined[-1] = FeatureLocation(min(last.start, part.start), max(last.end, part.end), strand=part.strand)
            else:
                joined.append(part)
        new_parts = joined

        if len(new_parts) == 1:
            feat_loc = new_parts[0]
        else:
            feat_loc = CompoundLocation(new_parts)

        new_feat = SeqFeature(location=feat_loc, type=feat.type, qualifiers=feat.qualifiers)
        new_features.append(new_feat)

    new_features.sort(key=lambda f: int(f.location.parts[0].start if hasattr(f.location, 'parts') else f.location.start))

    if source_feature:
        new_features.insert(0, source_feature)

    new_record = SeqRecord(
        new_seq,
        id=record.id,
        name=record.name,
        description=record.description,
        dbxrefs=list(record.dbxrefs),
        annotations=record.annotations.copy()
    )
    new_record.features = new_features
    new_record.annotations["topology"] = "circular"

    if "molecule_type" not in new_record.annotations:
        new_record.annotations["molecule_type"] = record.annotations.get("molecule_type", "DNA")

    return new_record

def find_feature_by_name(record, target_name):
    """First feature whose standardized name (COX1, ND4, trnL1, rrnS, CR, ...) equals the target,
    also standardized, so CO1/COI/cox1 find COX1 and "ND4" does not match ND4L.
    "trnL"/"trnS" also match trnL1/trnL2 and trnS1/trnS2."""
    raw = (target_name or "").strip()
    if not raw:
        return None
    target = canonical(raw) or raw
    t_low = target.lower()
    for feat in record.features:
        if feat.type == "source":
            continue
        name = feature_name(feat)
        if not name:
            continue
        n_low = name.lower()
        if n_low == t_low:
            return feat
        if t_low in ("trnl", "trns") and n_low in (t_low + "1", t_low + "2"):
            return feat
    # fallback: exact (case-insensitive) match of a raw qualifier value
    for feat in record.features:
        if feat.type == "source":
            continue
        for k in ("gene", "locus_tag", "product", "note"):
            if any(str(v).strip().lower() == raw.lower() for v in feat.qualifiers.get(k, [])):
                return feat
    return None

def main():
    st.markdown('<p class="main-header">🔄 Circular Genome Reorienter (Multi-GBK)</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Reorder circular GenBank sequences by aligning chosen feature to position 1.</p>', unsafe_allow_html=True)
    st.divider()

    uploaded_file = st.file_uploader("Select GenBank file (.gbk, .gb)", type=["gbk", "gb"])

    if uploaded_file is not None:
        file_content = uploaded_file.getvalue().decode("utf-8")
        records = list(SeqIO.parse(io.StringIO(file_content), "genbank"))

        if not records:
            st.error("No valid GenBank record found.")
            return

        # Output name keeps the original extension
        base_name, ext = os.path.splitext(uploaded_file.name)
        output_filename = f"{base_name}-reordened{ext}"

        st.success(f"File loaded: **{len(records)} sequence(s)** found.")

        mode = st.radio(
            "Anchoring mode:",
            ["Automatic by gene name (all sequences)", "Manual, per sequence"]
        )

        selected_shifts = []

        if mode == "Automatic by gene name (all sequences)":
            gene_target = st.text_input("Target gene name (e.g. COX1, CYTB, ND1, ATP6, trnV):", "trnV")

            for i, record in enumerate(records):
                matched_feat = find_feature_by_name(record, gene_target)
                if matched_feat:
                    shift = feature_start(matched_feat, len(record.seq))
                    st.write(f"✅ **{record.id}**: gene '{gene_target}' found at position {shift + 1}")
                    if matched_feat.location.strand == -1:
                        st.caption("This gene is on the minus strand: the new sequence begins with its 3' end.")
                else:
                    shift = 0
                    st.warning(f"⚠️ **{record.id}**: gene '{gene_target}' not found. Start position left unchanged.")
                selected_shifts.append(shift)

        else:
            for i, record in enumerate(records):
                with st.expander(f"🧬 Sequence {i+1}: {record.id} ({len(record.seq)} bp)", expanded=False):
                    if not record.features:
                        st.warning("No feature found in this sequence.")
                        selected_shifts.append(0)
                    else:
                        valid_feats = [(idx, feat) for idx, feat in enumerate(record.features) if feat.type != "source"]
                        if not valid_feats:
                            valid_feats = list(enumerate(record.features))

                        options = [format_feature_label(idx, feat) for idx, feat in valid_feats]

                        selected_option = st.selectbox(
                            f"Feature to start {record.id} at:",
                            options=options,
                            key=f"select_feat_{i}_{record.id}"
                        )

                        selected_idx = int(selected_option.split(']')[0].replace('[', ''))
                        shift_position = feature_start(record.features[selected_idx], len(record.seq))
                        selected_shifts.append(shift_position)
                        st.info(f"New start position (0-based): **{shift_position}**")

        st.divider()
        linear = [r.id for r in records if r.annotations.get("topology") == "linear"]
        if linear:
            st.warning("Marked as linear in the file: " + ", ".join(linear) + ". Reorienting joins the two ends "
                       "and marks the result as circular; do it only if the genome is complete.")

        if st.button("Reorient Sequences"):
            reordered_records = []
            for record, shift in zip(records, selected_shifts):
                new_rec = rotate_gbk(record, shift)
                reordered_records.append(new_rec)

            output_io = io.StringIO()
            SeqIO.write(reordered_records, output_io, "genbank")
            st.session_state["reordered_bytes"] = output_io.getvalue().encode("utf-8")
            st.session_state["output_filename"] = output_filename
            st.success(f"All {len(reordered_records)} sequences were reoriented!")

        if "reordered_bytes" in st.session_state:
            st.download_button(
                label="📥 Download Reoriented Multi-GenBank",
                data=st.session_state["reordered_bytes"],
                file_name=st.session_state.get("output_filename", "reordered-reordened.gbk"),
                mime="text/plain", on_click="ignore"
            )

if __name__ == "__main__":
    main()
