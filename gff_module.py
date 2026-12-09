from datetime import datetime
import io
from BCBio import GFF
from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature
import pandas as pd
import streamlit as st


def get_protein_product_name(gene_name: str) -> str:
    """Maps mitochondrial gene names to the official GenBank product descriptions."""
    g = gene_name.lower().replace("gene_", "")
    mapping = {
        "nad1": "NADH dehydrogenase subunit 1",
        "nd1": "NADH dehydrogenase subunit 1",
        "nad2": "NADH dehydrogenase subunit 2",
        "nd2": "NADH dehydrogenase subunit 2",
        "cox1": "cytochrome c oxidase subunit I",
        "coi": "cytochrome c oxidase subunit I",
        "cox2": "cytochrome c oxidase subunit II",
        "coii": "cytochrome c oxidase subunit II",
        "atp8": "ATP synthase F0 subunit 8",
        "atp6": "ATP synthase F0 subunit 6",
        "cox3": "cytochrome c oxidase subunit III",
        "coiii": "cytochrome c oxidase subunit III",
        "nad3": "NADH dehydrogenase subunit 3",
        "nd3": "NADH dehydrogenase subunit 3",
        "nad4l": "NADH dehydrogenase subunit 4L",
        "nd4l": "NADH dehydrogenase subunit 4L",
        "nad4": "NADH dehydrogenase subunit 4",
        "nd4": "NADH dehydrogenase subunit 4",
        "nad5": "NADH dehydrogenase subunit 5",
        "nd5": "NADH dehydrogenase subunit 5",
        "nad6": "NADH dehydrogenase subunit 6",
        "nd6": "NADH dehydrogenase subunit 6",
        "cob": "cytochrome b",
        "cytb": "cytochrome b",
    }
    return mapping.get(g, f"{gene_name} protein")


def extract_gff_and_fasta_content(gff_file, fasta_file=None):
    """
    Returns the GFF3 annotation text and the FASTA sequence text.
    If the GFF3 has a ##FASTA section the sequence is read from it; a separately uploaded
    FASTA file takes priority.
    """
    gff_text = gff_file.getvalue().decode("utf-8") if gff_file else ""
    fasta_text = fasta_file.getvalue().decode("utf-8") if fasta_file else ""

    gff_annotation_text = gff_text
    embedded_fasta = ""

    if "##FASTA" in gff_text:
        parts = gff_text.split("##FASTA", 1)
        gff_annotation_text = parts[0]
        embedded_fasta = parts[1].strip()

    # Without a separate FASTA, use the ##FASTA section of the GFF3
    if not fasta_text.strip() and embedded_fasta:
        fasta_text = embedded_fasta

    return gff_annotation_text, fasta_text


def sanitize_and_format_features(record, organism_name: str):
    """Converts GFF features to GenBank conventions (CDS, tRNA, rRNA and source feature)."""
    new_features = []

    # 1. Fix/create the 'source' feature with the organism name taken from the ID
    source_feats = [f for f in record.features if f.type == "source"]
    seq_len = len(record.seq) if record.seq else 0

    if source_feats:
        src = source_feats[0]
        src.qualifiers["organism"] = [organism_name]
        src.qualifiers["organelle"] = ["mitochondrion"]
        src.qualifiers["mol_type"] = ["genomic DNA"]
        new_features.append(src)
    else:
        new_features.append(
            SeqFeature(
                FeatureLocation(0, seq_len),
                type="source",
                qualifiers={
                    "organism": organism_name,
                    "organelle": "mitochondrion",
                    "mol_type": "genomic DNA",
                },
            )
        )

    # 2. Process the other annotations (genes, tRNAs, rRNAs and CDSs)
    for feat in record.features:
        if feat.type == "source":
            continue

        gene_name = ""
        for key in ["gene", "gene_id", "Name", "ID"]:
            if key in feat.qualifiers and feat.qualifiers[key]:
                val = feat.qualifiers[key]
                val = val[0] if isinstance(val, list) else str(val)
                gene_name = val.replace("gene_", "").strip()
                if gene_name:
                    break

        if not gene_name:
            gene_name = "unknown"

        raw_type = feat.type.lower()
        g_lower = gene_name.lower()

        # tRNA
        if g_lower.startswith("trn") or "trna" in raw_type:
            clean_feat = SeqFeature(
                location=feat.location,
                type="tRNA",
                qualifiers={
                    "gene": gene_name,
                    "product": f"tRNA-{gene_name.replace('trn', '').replace('tRNA-', '').upper()}",
                },
            )
            new_features.append(clean_feat)

        # rRNA
        elif (
            g_lower in ["rrns", "rrnl", "12s", "16s"]
            or "rrna" in raw_type
            or "rrn" in g_lower
        ):
            prod_name = (
                "12S ribosomal RNA"
                if g_lower in ["rrns", "12s"]
                else (
                    "16S ribosomal RNA"
                    if g_lower in ["rrnl", "16s"]
                    else f"{gene_name} ribosomal RNA"
                )
            )
            clean_feat = SeqFeature(
                location=feat.location,
                type="rRNA",
                qualifiers={"gene": gene_name, "product": prod_name},
            )
            new_features.append(clean_feat)

        # CDS e Gene
        else:
            gene_feat = SeqFeature(
                location=feat.location,
                type="gene",
                qualifiers={"gene": gene_name},
            )
            new_features.append(gene_feat)

            cds_qualifiers = {
                "gene": gene_name,
                "product": get_protein_product_name(gene_name),
                "transl_table": "2",
            }

            if record.seq and len(record.seq) > 0:
                try:
                    cds_seq = feat.extract(record.seq)
                    protein_seq = str(cds_seq.translate(table=2, cds=False)).rstrip(
                        "*"
                    )
                    if protein_seq:
                        cds_qualifiers["translation"] = protein_seq
                except Exception:
                    pass

            cds_feat = SeqFeature(
                location=feat.location, type="CDS", qualifiers=cds_qualifiers
            )
            new_features.append(cds_feat)

    record.features = new_features


def render_gff_converter():
    st.title("🔄 GFF3 (with ##FASTA) to GBK Converter")
    st.write(
        "Upload your GFF3 file (with an embedded `##FASTA` section, or a separate FASTA file)."
    )

    if "complete_gff" not in st.session_state:
        st.session_state.complete_gff = None
    if "gbk_text" not in st.session_state:
        st.session_state.gbk_text = None

    col1, col2 = st.columns(2)
    with col1:
        gff_file = st.file_uploader(
            "Upload GFF3 file", type=["gff", "gff3", "txt"]
        )
    with col2:
        fasta_file = st.file_uploader(
            "Upload FASTA file (optional if the GFF3 has ##FASTA)",
            type=["fasta", "fa", "fna", "txt"],
        )

    if gff_file:
        try:
            gff_annotation_text, fasta_text = extract_gff_and_fasta_content(
                gff_file, fasta_file
            )

            if not fasta_text.strip():
                st.warning(
                    "⚠️ No FASTA sequence found. Please include the "
                    "`##FASTA` section in your GFF3 file or upload a separate FASTA file."
                )
                return

            fasta_handle = io.StringIO(fasta_text)
            fasta_records = list(SeqIO.parse(fasta_handle, "fasta"))
            fasta_ids = [rec.id for rec in fasta_records]
            fasta_id_set = set(fasta_ids)

            if not fasta_ids:
                st.error("❌ No valid FASTA header found.")
                return

            gff_ids = []
            for line in gff_annotation_text.splitlines():
                if line.strip() and not line.startswith("#"):
                    parts = line.split("\t")
                    if len(parts) >= 1:
                        seq_id = parts[0].strip()
                        if seq_id not in gff_ids:
                            gff_ids.append(seq_id)

            if not gff_ids:
                st.error("❌ No valid sequence ID found in the GFF.")
                return

            concordance_data = []
            for gff_id in gff_ids:
                matched_id = gff_id if gff_id in fasta_id_set else None
                status = "✅ Matched" if matched_id else "⚠️ Mismatch"
                concordance_data.append(
                    {
                        "GFF Sequence ID": gff_id,
                        "Matched FASTA ID": matched_id,
                        "Status": status,
                    }
                )

            df_concordance = pd.DataFrame(concordance_data)

            st.subheader("📋 ID Matching Table")
            edited_df = st.data_editor(
                df_concordance,
                column_config={
                    "GFF Sequence ID": st.column_config.TextColumn(
                        "GFF ID", disabled=True
                    ),
                    "Matched FASTA ID": st.column_config.SelectboxColumn(
                        "Target FASTA ID", options=[None] + fasta_ids
                    ),
                    "Status": st.column_config.TextColumn(
                        "Status", disabled=True
                    ),
                },
                hide_index=True,
                use_container_width=True,
                key="id_concordance_editor",
            )

            with st.expander("⚙️ GenBank Settings", expanded=True):
                mc1, mc2 = st.columns(2)
                with mc1:
                    topology_input = st.selectbox(
                        "Topology", options=["circular", "linear"], index=0
                    )
                with mc2:
                    division_input = st.text_input("Data Division", value="VRT")

            id_mapping = {}
            unmapped_gff_ids = []
            for _, row in edited_df.iterrows():
                gff_id = row["GFF Sequence ID"]
                target_id = row["Matched FASTA ID"]
                if target_id and target_id in fasta_id_set:
                    id_mapping[gff_id] = target_id
                else:
                    unmapped_gff_ids.append(gff_id)

            run_merge = st.button(
                "⚡ Process and Convert to GBK",
                type="primary",
                disabled=bool(unmapped_gff_ids),
                use_container_width=True,
            )

            if run_merge:
                updated_gff_lines = []
                for line in gff_annotation_text.splitlines():
                    if line.strip() and not line.startswith("#"):
                        parts = line.split("\t")
                        orig_id = parts[0].strip()
                        if orig_id in id_mapping:
                            parts[0] = id_mapping[orig_id]
                        updated_gff_lines.append("\t".join(parts))
                    else:
                        updated_gff_lines.append(line)

                processed_gff_text = "\n".join(updated_gff_lines)

                # Build the standard GFF3 layout with the ##FASTA section at the end
                complete_gff_data = (
                    f"{processed_gff_text.strip()}\n##FASTA\n{fasta_text.strip()}\n"
                )

                fasta_handle = io.StringIO(fasta_text)
                seq_dict = SeqIO.to_dict(SeqIO.parse(fasta_handle, "fasta"))

                # Parse annotations and sequences from the GFF3 + ##FASTA text
                gff_handle = io.StringIO(complete_gff_data)
                gff_records = list(GFF.parse(gff_handle, base_dict=seq_dict))

                current_date = datetime.now().strftime("%d-%b-%Y").upper()

                for record in gff_records:
                    seq_id = record.id.strip()
                    organism_name = seq_id.replace("_", " ")

                    clean_locus_name = seq_id.replace(" ", "_")
                    record.name = clean_locus_name[:16]

                    record.description = (
                        f"{organism_name} mitochondrion, complete genome."
                    )

                    record.annotations["molecule_type"] = "genomic DNA"
                    record.annotations["topology"] = topology_input
                    record.annotations["data_file_division"] = (
                        division_input.strip() if division_input else "VRT"
                    )
                    record.annotations["date"] = current_date
                    record.annotations["organism"] = organism_name
                    record.annotations["source"] = f"mitochondrion {organism_name}"

                    sanitize_and_format_features(record, organism_name)

                gbk_buffer = io.StringIO()
                SeqIO.write(gff_records, gbk_buffer, "genbank")

                st.session_state.complete_gff = complete_gff_data
                st.session_state.gbk_text = gbk_buffer.getvalue()

            if st.session_state.complete_gff and st.session_state.gbk_text:
                st.success("✅ GBK file generated!")
                btn1, btn2 = st.columns(2)
                with btn1:
                    st.download_button(
                        "📥 Download Complete GFF3 (with ##FASTA)",
                        st.session_state.complete_gff,
                        "complete_sequence.gff3",
                        "text/plain",
                        use_container_width=True, on_click="ignore"
                    )
                with btn2:
                    st.download_button(
                        "📥 Download GBK File",
                        st.session_state.gbk_text,
                        "converted_sequence.gbk",
                        "text/plain",
                        use_container_width=True, on_click="ignore"
                    )

        except Exception as e:
            st.error(f"❌ Error processing the files: {str(e)}")


def main():
    st.set_page_config(page_title="GFF3 / GBK Converter", layout="wide")
    render_gff_converter()


if __name__ == "__main__":
    main()
