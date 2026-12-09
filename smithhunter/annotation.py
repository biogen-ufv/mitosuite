"""Anotação genômica mitocondrial (GenBank .gb/.gbk e GFF3) e exportação BED/GFF3 para IGV."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .io_utils import ensure_dir, open_maybe_gzip

_GB_COORD_RE = re.compile(r"<?(\d+)\.\.>?(\d+)")
_GB_QUAL_RE = re.compile(r'/(\w+)="([^"]*)"')


@dataclass(frozen=True)
class MitoFeature:
    chrom: str
    feature_type: str   # "PCG", "tRNA", "rRNA", "D-loop", "Other"
    name: str
    start: int          # 0-based inclusive
    end: int            # 0-based exclusive
    strand: str         # "+" ou "-"


def _normalize_feature_type(raw_type: str) -> str | None:
    t = raw_type.strip().lower()
    if t in ("cds", "gene", "mrna"):
        return "PCG"
    if t == "trna":
        return "tRNA"
    if t == "rrna":
        return "rRNA"
    if t in ("d-loop", "d_loop", "control_region", "rep_origin", "misc_feature"):
        return "D-loop"
    return None


_CONTROL_RE = re.compile(r"control region|d-loop|dloop|a\+t[- ]rich|ncr\b|non-?coding region", re.I)


def parse_genbank_features(gb_path: Path, record_id: str | None = None) -> list[MitoFeature]:
    """CDS, tRNA, rRNA and control region of a mitochondrial GenBank record (Biopython), 0-based.
    A feature across the origin (join(16000..16569,1..200)) gives one MitoFeature per part, so it
    never covers the whole genome; misc_feature only counts when it says control region / D-loop."""
    from Bio import SeqIO
    if not gb_path.exists():
        return []
    features: list[MitoFeature] = []
    with open_maybe_gzip(gb_path, "rt") as fh:
        for rec in SeqIO.parse(fh, "genbank"):
            if record_id and record_id not in (rec.id, rec.name, rec.id.split(".")[0]):
                continue
            for f in rec.features:
                t = f.type.lower()
                text = " ".join(str(v) for k in ("note", "product", "gene", "standard_name")
                                for v in f.qualifiers.get(k, []))
                if t == "cds":
                    ftype = "PCG"
                elif t == "trna":
                    ftype = "tRNA"
                elif t == "rrna":
                    ftype = "rRNA"
                elif t in ("d-loop", "d_loop", "control_region") or (t in ("misc_feature", "rep_origin",
                                                                            "misc_rna") and _CONTROL_RE.search(text)):
                    ftype = "D-loop"
                else:
                    continue
                name = (f.qualifiers.get("gene") or f.qualifiers.get("product") or [ftype])[0].strip()
                if len(name) > 24:
                    name = name[:23] + "…"
                for part in f.location.parts:
                    strand = "-" if part.strand == -1 else "+"
                    features.append(MitoFeature(chrom=rec.id, feature_type=ftype, name=name,
                                                start=int(part.start), end=int(part.end), strand=strand))
            if record_id or features:
                break
    features.sort(key=lambda f: (f.start, f.end))
    return features


def circular_overlap(a_start: int, a_end: int, b_start: int, b_end: int, genome_len: int | None = None) -> int:
    """Overlap of two intervals on a circular genome (intervals may end past the origin)."""
    best = min(a_end, b_end) - max(a_start, b_start)
    if genome_len:
        for shift in (-genome_len, genome_len):
            best = max(best, min(a_end, b_end + shift) - max(a_start, b_start + shift))
    return max(0, best)


def best_feature(start: int, end: int, strand: str, features: list[MitoFeature],
                 genome_len: int | None = None) -> tuple[MitoFeature | None, int]:
    """Feature with the largest overlap; on a tie, the one on the same strand."""
    best, best_key = None, (0, 0)
    for feat in features:
        ov = circular_overlap(start, end, feat.start, feat.end, genome_len)
        key = (ov, int(feat.strand == strand))
        if ov > 0 and key > best_key:
            best, best_key = feat, key
    return best, best_key[0]


def parse_gff3_features(gff_path: Path) -> list[MitoFeature]:
    """Parser leve para arquivos GFF3/GTF de anotação mitocondrial."""
    if not gff_path.exists():
        return []
    features: list[MitoFeature] = []
    with open_maybe_gzip(gff_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            chrom, _, ftype, s_str, e_str, _, strand, _, attrs = parts[:9]
            if ftype.lower() == "gene":
                continue
            norm = _normalize_feature_type(ftype)
            if norm is None:
                continue
            try:
                start = max(0, int(s_str) - 1)
                end = max(start + 1, int(e_str))
            except ValueError:
                continue
            name = norm
            for key in ("Name=", "gene=", "product=", "gene_name ", "ID="):
                idx = attrs.find(key)
                if idx != -1:
                    val = attrs[idx + len(key) :].split(";")[0].strip().strip('"')
                    if val:
                        name = val
                        break
            features.append(
                MitoFeature(
                    chrom=chrom,
                    feature_type=norm,
                    name=name[:24],
                    start=start,
                    end=end,
                    strand="-" if strand == "-" else "+",
                )
            )
    features.sort(key=lambda f: (f.start, f.end))
    return features


def load_mito_annotation(annot_path: Path) -> list[MitoFeature]:
    """Carrega anotação mitocondrial a partir de GenBank (.gb/.gbk) ou GFF3/GTF."""
    low = annot_path.name.lower()
    if low.endswith((".gb", ".gbk", ".gbff", ".genbank", ".gb.gz", ".gbk.gz")):
        return parse_genbank_features(annot_path)
    return parse_gff3_features(annot_path)


def annotate_clusters_with_features(
    clusters_rows: list[dict],
    features: list[MitoFeature],
    genome_len: int | None = None,
) -> list[dict]:
    """
    Annotates each smithRNA cluster with the overlapping mitochondrial element (tRNA/rRNA/PCG/
    D-loop/Intergenic, gene, sense/antisense, % overlap); circular coordinates.
    """
    annotated: list[dict] = []
    for row in clusters_rows:
        item = dict(row)
        c_start = int(item.get("start", 0))
        c_end = int(item.get("end", c_start + 1))
        c_len = max(1, c_end - c_start)
        c_strand = str(item.get("strand", "+"))
        best_feat, best_ov = best_feature(c_start, c_end, c_strand, features, genome_len)
        if best_feat is not None:
            item["mito_feature_type"] = best_feat.feature_type
            item["mito_gene"] = best_feat.name
            item["mito_orientation"] = "sense" if best_feat.strand == c_strand else "antisense"
            item["mito_overlap_pct"] = round((best_ov / c_len) * 100.0, 1)
        else:
            item["mito_feature_type"] = "Intergenic"
            item["mito_gene"] = "Intergenic"
            item["mito_orientation"] = "intergenic"
            item["mito_overlap_pct"] = 0.0
        annotated.append(item)
    return annotated


def export_clusters_bed(clusters_rows: list[dict], out_bed: Path) -> Path:
    """Exporta loci de smithRNAs em formato BED6 compatível com IGV / UCSC."""
    ensure_dir(out_bed.parent)
    with open(out_bed, "w", encoding="utf-8") as fh:
        fh.write('track name="SmithHunterPy_smithRNAs" description="Presumptive/Candidate smithRNAs" useScore=1\n')
        for row in clusters_rows:
            chrom = str(row.get("chrom", "mtDNA"))
            start = max(0, int(row.get("start", 0)))
            end = max(start + 1, int(row.get("end", start + 22)))
            name = str(row.get("cluster_id", "smithRNA"))
            score = min(1000, int(row.get("total_reads", 100)))
            strand = str(row.get("strand", "+"))
            fh.write(f"{chrom}\t{start}\t{end}\t{name}\t{score}\t{strand}\n")
    return out_bed


def export_clusters_gff3(clusters_rows: list[dict], out_gff3: Path) -> Path:
    """Exporta loci de smithRNAs em formato GFF3 padrão para IGV e integração com pipelines."""
    ensure_dir(out_gff3.parent)
    with open(out_gff3, "w", encoding="utf-8") as fh:
        fh.write("##gff-version 3\n")
        for row in clusters_rows:
            chrom = str(row.get("chrom", "mtDNA"))
            start_1 = max(1, int(row.get("start", 0)) + 1)
            end_1 = max(start_1, int(row.get("end", start_1)))
            score = row.get("total_reads", ".")
            strand = str(row.get("strand", "+"))
            cid = str(row.get("cluster_id", "smithRNA"))
            attrs = [f"ID={cid}", f"Name={cid}"]
            if row.get("rep_seq"):
                attrs.append(f"sequence={row['rep_seq']}")
            if row.get("conservation_5p") is not None:
                attrs.append(f"cons5p={row['conservation_5p']}")
            if row.get("mito_gene"):
                attrs.append(f"mito_gene={row['mito_gene']}")
            if row.get("mito_feature_type"):
                attrs.append(f"mito_region={row['mito_feature_type']}")
            fh.write(f"{chrom}\tSmithHunterPy\tsmithRNA\t{start_1}\t{end_1}\t{score}\t{strand}\t.\t{';'.join(attrs)}\n")
    return out_gff3
