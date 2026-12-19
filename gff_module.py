from datetime import datetime
import io
from BCBio import GFF
from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature

from ringmap.genes import ALL_GENES as ALL_GENE_NAMES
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


def _wrap_circular(loc, seq_len: int):
    """GFF3 writes a feature across the origin of a circular sequence with end > sequence length
    (16957..17021 on 17017 bp): GenBank needs join(16957..17017,1..4)."""
    from Bio.SeqFeature import CompoundLocation, SimpleLocation

    if not seq_len or loc is None or int(loc.end) <= seq_len or len(loc.parts) != 1 or int(loc.start) >= seq_len:
        return loc
    a = SimpleLocation(int(loc.start), seq_len, loc.strand)
    b = SimpleLocation(0, int(loc.end) - seq_len, loc.strand)
    return CompoundLocation([a, b] if loc.strand != -1 else [b, a])


def _gff_table(record, default: int = 2) -> int:
    """Genetic code of a GFF record: transl_table of the region / any feature, else vertebrate mito (2)."""
    for f in [x for top in record.features for x in (top, *_leaves(top, "CDS"))]:
        for k in ("transl_table", "Transl_table", "genetic_code"):
            v = f.qualifiers.get(k)
            v = v[0] if isinstance(v, list) else v
            if v and str(v).isdigit():
                return int(v)
    return default


def _leaves(feat, kind: str) -> list:
    """Sub-features of a type at any depth, in file order."""
    out = []
    for f in getattr(feat, "sub_features", None) or []:
        out += ([f] if f.type == kind else []) + _leaves(f, kind)
    return out


def _joined(feats: list):
    """One location for the pieces (exons) of a gene, 5' to 3', and its /codon_start from the phase of the
    first piece."""
    from Bio.SeqFeature import CompoundLocation

    feats = sorted(feats, key=lambda f: int(f.location.start), reverse=feats[0].location.strand == -1)
    phase = (feats[0].qualifiers.get("phase") or ["0"])[0]
    parts = []
    for f in feats:
        if f.location not in parts:
            parts.append(f.location)
    return (parts[0] if len(parts) == 1 else CompoundLocation(parts)), int(phase) + 1 if phase in ("1", "2") else 1


def _flatten(features: list) -> list:
    """GFF features as [(feature, coding location, codon_start)]: the CDS pieces (else the exons) of a gene
    joined; pieces of one CDS written without a parent (same ID) joined too. A parent with CDS of different
    IDs and names (an operon) gives one entry for each."""
    out, by_id = [], {}
    for f in features:
        fid = (f.qualifiers.get("ID") or [None])[0]
        if f.type == "CDS" and fid and not getattr(f, "sub_features", None):
            if (fid, f.location.strand) in by_id:
                by_id[(fid, f.location.strand)].append(f)
                continue
            by_id[(fid, f.location.strand)] = group = [f]
            out.append((f, group))
            continue
        pieces = _leaves(f, "CDS") or _leaves(f, "exon")
        groups = {}
        for p in pieces:
            q = p.qualifiers
            key = (q.get("ID") or [""])[0] if p.type == "CDS" else ""
            groups.setdefault(key, []).append(p)
        names = {tuple(g[0].qualifiers.get("gene") or g[0].qualifiers.get("Name") or g[0].qualifiers.get("product") or ())
                 for g in groups.values()}
        if len(groups) > 1 and len(names) > 1:
            out += [(g[0], g) for g in groups.values()]
        else:
            out.append((f, next(iter(groups.values()), [f])))          # isoforms: the first one
    return [(f, *_joined(g)) for f, g in out]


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

    # 2. Genes by the shared normalizer (common.genes): tRNA/rRNA/CDS/D-loop; the GFF 'region' (whole
    #    sequence), 'gene' parents of an RNA and unknown types are not turned into protein genes

    from Bio.SeqFeature import SimpleLocation

    from common.genes import canonical, translate_cds
    from ringmap.genes import AA3, EXTRA_PCGS, PCGS
    PCG = set(PCGS) | set(EXTRA_PCGS)

    table = _gff_table(record)
    rrna_product = {"rrnS": "12S ribosomal RNA", "rrnL": "16S ribosomal RNA"}
    seen = set()
    entries = _flatten([f for f in record.features if f.type not in (
        "source", "region", "chromosome", "sequence_region")])
    spliced = {(int(c.start), int(c.end), c.strand) for _, c, _ in entries if len(c.parts) > 1}
    for feat, coding, codon_start in entries:
        if feat.type == "gene" and len(coding.parts) == 1 \
                and (int(coding.start), int(coding.end), coding.strand) in spliced:
            continue                          # its CDS, written apart, has the exons
        feat.location = _wrap_circular(feat.location, seq_len)
        coding = _wrap_circular(coding, seq_len)
        q = dict(feat.qualifiers)
        for child in _leaves(feat, "CDS")[:1]:             # the name may be only in the CDS
            for k, v in child.qualifiers.items():
                q.setdefault(k, v)
        texts = [str(v) for k in ("gene", "Name", "product", "gene_id", "ID", "note")
                 for v in (q.get(k) if isinstance(q.get(k), list) else [q.get(k)] if q.get(k) else [])]
        name = ""
        for t in texts:
            c = canonical(t.replace("gene-", "").replace("gene_", "").replace("trna-", "").replace("rrna-", ""))
            if c in ALL_GENE_NAMES or c in ("CR", "trnL", "trnS") or c in EXTRA_PCGS:
                name = c
                break
        raw = (texts[0] if texts else "unknown").replace("gene-", "").replace("gene_", "")
        spans = [(name or raw, int(x.start), int(x.end), x.strand) for x in (feat.location, coding)]
        if any(k in seen for k in spans):     # a 'gene' parent and its RNA/CDS child: one locus
            continue
        seen.update(spans)
        whole = feat.location                 # the gene: exons and introns, in pieces only across the origin
        if len(coding.parts) > 1 and len(whole.parts) == 1 and not (
                int(coding.start) == 0 and int(coding.end) == seq_len):
            whole = SimpleLocation(min(int(coding.start), int(whole.start)), max(int(coding.end), int(whole.end)),
                                   coding.strand)
        if name.startswith("trn"):
            new_features.append(SeqFeature(location=coding, type="tRNA", qualifiers={
                "gene": name, "product": f"tRNA-{AA3[name[3]]}"}))
        elif name in rrna_product:
            new_features.append(SeqFeature(location=coding, type="rRNA", qualifiers={
                "gene": name, "product": rrna_product[name]}))
        elif name == "CR" or feat.type.lower() in ("d_loop", "d-loop", "control_region"):
            new_features.append(SeqFeature(location=feat.location, type="D-loop",
                                           qualifiers={"note": "control region"}))
        elif name in PCG:
            new_features.append(SeqFeature(location=whole, type="gene", qualifiers={"gene": name}))
            cds_q = {"gene": name, "product": get_protein_product_name(name), "transl_table": str(table)}
            if codon_start > 1:
                cds_q["codon_start"] = str(codon_start)
            if record.seq and len(record.seq) > 0:
                try:
                    prot = translate_cds(coding.extract(record.seq), table, codon_start)
                    if prot:
                        cds_q["translation"] = prot
                except Exception:
                    pass
            new_features.append(SeqFeature(location=coding, type="CDS", qualifiers=cds_q))
        else:                                  # OL, repeats, unknown ORFs...: kept, not as a protein gene
            new_features.append(SeqFeature(location=feat.location, type="misc_feature",
                                           qualifiers={"note": raw}))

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
