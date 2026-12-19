"""Pure-Python parsers for mitochondrial genomes (GenBank, FASTA, GFF3) and NCBI Entrez fetch."""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import GeneFeature, GenomeRecord

# Canonical mitochondrial feature types we keep as host-gene annotations
TRACKED_FEATURE_TYPES = {
    "CDS",
    "rRNA",
    "tRNA",
    "D-loop",
    "rep_origin",
    "misc_feature",
    "ncRNA",
    "tmRNA",
}

_GFF_TYPE_MAP = {
    "cds": "CDS",
    "rrna": "rRNA",
    "trna": "tRNA",
    "d_loop": "D-loop",
    "d-loop": "D-loop",
    "control_region": "D-loop",
    "origin_of_replication": "rep_origin",
    "rep_origin": "rep_origin",
    "ncrna": "ncRNA",
    "misc_feature": "misc_feature",
}


_REFSEQ_PREFIX_RE = re.compile(r"^[A-Z]{2}_\d")
_FASTA_ORG_RE = re.compile(r"\[organism=([^\]]+)\]", re.I)


def clean_species_name(text: str) -> str:
    """Remove underscores from species/sample names while keeping RefSeq prefixes (e.g. NC_024682.1) intact."""
    s = str(text or "").strip()
    if not s or s in (".", "-"):
        return ""
    tokens: List[str] = []
    for tok in s.split():
        if _REFSEQ_PREFIX_RE.match(tok):
            m = re.match(r"^([A-Z]{2}_\d+(?:\.\d+)?)(?:_(.+))?$", tok)
            if m and m.group(2):
                tokens.append(m.group(1))
                tokens.append(m.group(2).replace("_", " "))
            else:
                tokens.append(tok)
        else:
            tokens.append(tok.replace("_", " "))
    cleaned = " ".join(" ".join(tokens).split()).strip()
    return "" if cleaned in (".", "-") else cleaned


def is_organism_derived_id(rec_id: str, organism: str) -> bool:
    """Return True if `rec_id` is empty, matches `organism`, or is a truncated prefix (e.g. 16-char LOCUS)."""
    cid = clean_species_name(rec_id).lower()
    corg = clean_species_name(organism).lower()
    if not cid:
        return True
    if not corg:
        return False
    if cid == corg:
        return True
    if corg.startswith(cid) and len(cid) >= 6:
        return True
    cid_compact = re.sub(r"[\s_\-]+", "", cid)
    corg_compact = re.sub(r"[\s_\-]+", "", corg)
    return len(cid_compact) >= 6 and corg_compact.startswith(cid_compact)


def format_genome_header_label(genome: GenomeRecord) -> str:
    """Format 'Organism (ACCESSION)' only when accession is distinct from the organism name."""
    primary = clean_species_name(genome.organism or genome.name) or genome.accession or genome.record_id
    acc = (genome.accession or genome.record_id or "").strip()
    if acc and not is_organism_derived_id(acc, primary):
        return f"{primary} ({acc})"
    return primary


def preferred_genome_stem(genome: GenomeRecord) -> str:
    """Return a clean file-name stem: real accession when distinct, otherwise full organism/name."""
    primary = clean_species_name(genome.organism or genome.name)
    acc = (genome.accession or genome.record_id or "").strip()
    if acc and not is_organism_derived_id(acc, primary):
        return acc
    return primary or acc or "smaug"


def _clean_sequence(raw: str) -> str:
    return re.sub(r"[^ACGTURYKMSWBDHVNacgturykmswbdhvn]", "", raw).upper().replace("U", "T")


def _parse_genbank_location(loc_str: str) -> Tuple[int, int, int, List[Tuple[int, int]]]:
    """Parse a GenBank location string into (start, end, strand, segments).

    Handles:
      - 3307..4262
      - complement(14149..14673)
      - join(16024..16569,1..576)
      - complement(join(1..100,16400..16569))
      - <1..>500, 1234
    """
    s = loc_str.strip().replace(" ", "")
    strand = -1 if "complement(" in s else 1

    # Remove operators to extract coordinate pairs
    inner = re.sub(r"(complement|join|order)\(", "", s).replace(")", "")
    parts = inner.split(",")
    segments: List[Tuple[int, int]] = []
    for part in parts:
        cleaned = part.replace("<", "").replace(">", "")
        if ".." in cleaned:
            a, b = cleaned.split("..", 1)
            if a.isdigit() and b.isdigit():
                segments.append((int(a), int(b)))
        elif "^" in cleaned:
            a, b = cleaned.split("^", 1)
            if a.isdigit() and b.isdigit():
                segments.append((int(a), int(b)))
        elif cleaned.isdigit():
            pos = int(cleaned)
            segments.append((pos, pos))

    if not segments:
        return 1, 1, strand, [(1, 1)]

    if len(segments) == 1:
        start, end = segments[0]
        return start, end, strand, segments

    # Multi-segment join: could be circular wrap (e.g., 16024..16569, 1..576)
    # Sort segments appropriately: if one ends near genome end and next starts at 1, keep order
    start = segments[0][0]
    end = segments[-1][1]
    return start, end, strand, segments


def _is_domain_annotation(qualifiers: Dict[str, str]) -> bool:
    """NCBI conserved-domain annotations (CDD "Region:" spans and binding/active "site" sets) inside a gene:
    they repeat the gene they sit in and are neither drawn nor used as host features."""
    note = qualifiers.get("note", "")
    return "CDD:" in qualifiers.get("db_xref", "") or bool(re.search(r"Region:|\bsite\b", note))


_AA1 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
        "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
        "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}


_TRNA_PATTERNS = (
    re.compile(r"^t-?rna[-_ ]?f?([a-z]{3})(?![a-z])(.*)$", re.I),          # tRNA-Trp, tRNA Trp, tRNATrp
    re.compile(r"^trn[-_ ]?f?([a-z]{3})(?![a-z])(.*)$", re.I),             # trnTrp, trn-Leu(UUR)
    re.compile(r"^f?([a-z]{3})[-_ ]t-?rna\b(.*)$", re.I),                  # Trp-tRNA
    re.compile(r"^transfer[-_ ]rna[-_ ]f?([a-z]{3})(?![a-z])(.*)$", re.I),  # transfer RNA-Trp
)


def _trna_name(text: str) -> str:
    """trn + one-letter code (trnW; MITOS / MitoSuite convention) from the common tRNA spellings, keeping a
    Leu/Ser number (trnL2) or codon family (trnL(UUR)); "" when no amino acid is recognized. The first
    letter of the three-letter code is not the amino acid (Trp -> W, Asn -> N, Tyr -> Y)."""
    text = (text or "").strip()
    for pat in _TRNA_PATTERNS:
        m = pat.match(text)
        if m and m.group(1).capitalize() in _AA1:
            one, rest = _AA1[m.group(1).capitalize()], m.group(2).strip()
            if one in "LS":
                num = re.match(r"^[-_ ]?([12])\b", rest)
                if num:
                    return f"trn{one}{num.group(1)}"
                fam = re.search(r"\((?:CUN|UUR|AGN|AGY|AGR|UCN|[ACGTU]{3})\)", rest, re.I)
                return f"trn{one}{fam.group(0)}" if fam else f"trn{one}"
            return f"trn{one}"
    return ""


_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}

def _num(*values: str) -> str:
    """Regex for a subunit number written as a numeral or in roman digits, read to its end."""
    alts = []
    for v in values:
        alts.append(v)
        alts += [r for r, n in _ROMAN.items() if n == v]
    return r"(?:" + "|".join(alts) + r")(?![a-z0-9])"


_PRODUCT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"cytochrome\s*c?\s*oxidase\s*(?:subunit|polypeptide)?\s*" + _num("1")), "COX1"),
    (re.compile(r"cytochrome\s*c?\s*oxidase\s*(?:subunit|polypeptide)?\s*" + _num("2")), "COX2"),
    (re.compile(r"cytochrome\s*c?\s*oxidase\s*(?:subunit|polypeptide)?\s*" + _num("3")), "COX3"),
    (re.compile(r"cytochrome\s*[bB]\b"), "CYTB"),
    (re.compile(r"atp(?:ase)?\s*(?:synthase)?.*?(?:subunit|protein)?\s*" + _num("6")), "ATP6"),
    (re.compile(r"atp(?:ase)?\s*(?:synthase)?.*?(?:subunit|protein)?\s*" + _num("8")), "ATP8"),
    (re.compile(r"nadh(?:[- ]ubiquinone oxidoreductase)?.*?(?:subunit|chain)?\s*4\s*l(?![a-z0-9])"), "ND4L"),
] + [
    (re.compile(r"nadh(?:[- ]ubiquinone oxidoreductase)?.*?(?:subunit|chain)?\s*" + _num(str(i))), f"ND{i}")
    for i in range(1, 7)
] + [
    (re.compile(r"control region|d[- ]?loop"), "D-loop"),
]


def _normalize_feature_name(feat_type: str, qualifiers: Dict[str, str], idx: int) -> str:
    """Derive a clean, recognizable mitochondrial gene name."""
    gene = qualifiers.get("gene", "").strip()
    product = qualifiers.get("product", "").strip()
    note = qualifiers.get("note", "").strip()
    locus = qualifiers.get("locus_tag", "").strip()

    if feat_type == "D-loop":
        return gene or "D-loop"

    if feat_type in ("rep_origin", "misc_feature") and not gene:
        text = f"{product} {note}".lower()
        if re.search(r"origin of (the )?l(ight|-| )?(strand)?|l-strand origin|light strand origin", text):
            return "OL"
        if re.search(r"origin of (the )?h(eavy|-| )?(strand)?|h-strand origin|heavy strand origin", text):
            return "OH"
        if feat_type == "rep_origin":
            return "Ori"

    if feat_type == "tRNA":
        for text in (gene, product):
            t = _trna_name(text)
            if t:
                return t
        # one-letter gene names: trnW, trnW(uca), MITOS trnL1 (CUN); HGNC TRNW / MT-TL1 (TRNL1 = UUR,
        # i.e. MITOS trnL2: HGNC numbers Leu and Ser the other way round)
        m = re.match(r"^(trn|TRN|MT-?T)([A-Z])([12])?(\(.*\))?$", gene)
        if m and m.group(2) in _AA1.values():
            pre, one, num, ac = m.groups()
            if num and one in "LS" and pre != "trn":
                num = "2" if num == "1" else "1"
            return f"trn{one}{num or ''}{ac or ''}"

    if gene:
        return gene

    if feat_type == "rRNA" and product:
        low = product.lower()
        if "12s" in low or "s-rrna" in low or "small subunit" in low:
            return "12S rRNA"
        if "16s" in low or "l-rrna" in low or "large subunit" in low:
            return "16S rRNA"
        return product[:24]

    if feat_type == "tRNA" and product:
        return product[:16]

    if product:
        low = product.lower()
        # Shorten common mitochondrial CDS products. The numeral is read whole: "subunit III" is
        # COX3, not COX1 followed by stray text.
        for pat, short in _PRODUCT_PATTERNS:
            if pat.search(low):
                return short
        return product[:24]

    if note and "control region" in note.lower():
        return "D-loop"
    if locus:
        return locus
    return f"{feat_type}_{idx}"


def parse_genbank_text(text: str) -> GenomeRecord:
    """Parse a GenBank flatfile string into a GenomeRecord."""
    lines = text.splitlines()
    locus_name = "unknown"
    topology = "circular"
    accession = ""
    definition_lines: List[str] = []
    organism = ""
    source_organism = ""
    features: List[GeneFeature] = []
    seq_chunks: List[str] = []

    section = "HEADER"
    current_header_key = ""
    current_feat_type: Optional[str] = None
    current_loc_parts: List[str] = []
    current_qualifiers: Dict[str, str] = {}
    current_qual_key: Optional[str] = None
    detected_transl_table: Optional[int] = None

    def flush_feature() -> None:
        nonlocal current_feat_type, current_loc_parts, current_qualifiers, current_qual_key
        nonlocal detected_transl_table, source_organism
        if not current_feat_type:
            return
        ftype = current_feat_type
        if ftype == "source":
            src_org = clean_species_name(current_qualifiers.get("organism", ""))
            if src_org and not source_organism:
                source_organism = src_org
        # Treat misc_feature labeled as D-loop/control region as D-loop
        note_prod = (
            current_qualifiers.get("note", "") + " " + current_qualifiers.get("product", "")
        ).lower()
        if ftype in ("misc_feature", "rep_origin") and (
            "d-loop" in note_prod or "control region" in note_prod
        ):
            ftype = "D-loop"

        if ftype == "misc_feature" and _is_domain_annotation(current_qualifiers):
            ftype = ""      # conserved-domain region/site inside a gene, not a feature of its own

        if ftype in TRACKED_FEATURE_TYPES:
            loc_str = "".join(current_loc_parts)
            start, end, strand, segments = _parse_genbank_location(loc_str)
            tt = None
            if "transl_table" in current_qualifiers:
                try:
                    tt = int(current_qualifiers["transl_table"])
                    if detected_transl_table is None:
                        detected_transl_table = tt
                except ValueError:
                    tt = None
            codon_start = 1
            if "codon_start" in current_qualifiers:
                try:
                    codon_start = int(current_qualifiers["codon_start"])
                except ValueError:
                    codon_start = 1

            name = _normalize_feature_name(ftype, current_qualifiers, len(features) + 1)
            features.append(
                GeneFeature(
                    name=name,
                    feature_type=ftype,
                    start=start,
                    end=end,
                    strand=strand,
                    product=current_qualifiers.get("product", ""),
                    gene_id=current_qualifiers.get("gene", ""),
                    locus_tag=current_qualifiers.get("locus_tag", ""),
                    translation=current_qualifiers.get("translation", "").replace(" ", ""),
                    codon_start=codon_start,
                    transl_table=tt,
                    segments=segments,
                    qualifiers=dict(current_qualifiers),
                )
            )
        current_feat_type = None
        current_loc_parts = []
        current_qualifiers = {}
        current_qual_key = None

    for line in lines:
        if line.startswith("//"):
            flush_feature()
            break

        if section == "ORIGIN":
            seq_chunks.append(re.sub(r"[\d\s]+", "", line))
            continue

        if line.startswith("ORIGIN"):
            flush_feature()
            section = "ORIGIN"
            continue

        if line.startswith("FEATURES"):
            section = "FEATURES"
            continue

        if section == "HEADER":
            if line.startswith("LOCUS"):
                parts = line.split()
                if len(parts) >= 2:
                    locus_name = parts[1]
                if "linear" in line.lower():
                    topology = "linear"
                elif "circular" in line.lower():
                    topology = "circular"
                current_header_key = "LOCUS"
            elif line.startswith("DEFINITION"):
                definition_lines.append(line[12:].strip())
                current_header_key = "DEFINITION"
            elif line.startswith("ACCESSION"):
                parts = line[12:].strip().split()
                if parts:
                    accession = parts[0]
                current_header_key = "ACCESSION"
            elif line.startswith("VERSION"):
                parts = line[12:].strip().split()
                if parts:
                    accession = parts[0]
                current_header_key = "VERSION"
            elif line.startswith("  ORGANISM"):
                organism = line[12:].strip()
                current_header_key = "ORGANISM"
            elif line.startswith(" " * 12) and current_header_key == "DEFINITION":
                definition_lines.append(line.strip())
            elif line and not line[0].isspace():
                current_header_key = line.split()[0]
        elif section == "FEATURES":
            if len(line) > 5 and not line[5].isspace():
                # New feature entry starts at column 5
                flush_feature()
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    current_feat_type = parts[0]
                    current_loc_parts = [parts[1].strip()]
                    current_qualifiers = {}
                    current_qual_key = None
            elif current_feat_type is not None:
                stripped = line.strip()
                if stripped.startswith("/"):
                    # New qualifier
                    q_body = stripped[1:]
                    if "=" in q_body:
                        qk, qv = q_body.split("=", 1)
                        current_qual_key = qk.strip()
                        qv_clean = qv.strip()
                        if qv_clean.startswith('"'):
                            qv_clean = qv_clean[1:]
                        if qv_clean.endswith('"'):
                            qv_clean = qv_clean[:-1]
                        current_qualifiers[current_qual_key] = qv_clean
                    else:
                        current_qual_key = q_body.strip()
                        current_qualifiers[current_qual_key] = "true"
                elif current_qual_key is not None:
                    # Continuation of qualifier value
                    cont = stripped
                    if cont.endswith('"'):
                        cont = cont[:-1]
                    sep = "" if current_qual_key == "translation" else " "
                    current_qualifiers[current_qual_key] = (
                        current_qualifiers.get(current_qual_key, "") + sep + cont
                    ).strip()
                else:
                    # Continuation of location line
                    current_loc_parts.append(stripped)

    sequence = _clean_sequence("".join(seq_chunks))
    if not sequence:
        raise ValueError("No nucleotide sequence found in GenBank input.")

    # Deduplicate overlapping D-loop / identical features if both gene and CDS exist
    deduped = _deduplicate_features(features)

    clean_org = source_organism or clean_species_name(organism)
    rec_id = accession or locus_name
    clean_locus = clean_species_name(locus_name)
    desc = " ".join(definition_lines).strip() or clean_org or rec_id
    return GenomeRecord(
        record_id=rec_id,
        name=clean_org or clean_locus or rec_id,
        description=desc,
        sequence=sequence,
        topology=topology,
        organism=clean_org,
        accession=accession or locus_name,
        genetic_code=detected_transl_table or 2,
        features=deduped,
        source_format="genbank",
    )


def _deduplicate_features(features: List[GeneFeature]) -> List[GeneFeature]:
    """Keep canonical features clean and avoid duplicate identical intervals."""
    seen = set()
    result: List[GeneFeature] = []
    # Prioritize CDS, rRNA, tRNA, D-loop over misc_feature
    priority = {"CDS": 0, "rRNA": 1, "tRNA": 2, "D-loop": 3, "rep_origin": 4, "ncRNA": 5, "misc_feature": 6}
    ordered = sorted(features, key=lambda f: (priority.get(f.feature_type, 9), f.start))
    for feat in ordered:
        key = (feat.feature_type, feat.start, feat.end, feat.strand)
        if key in seen:
            continue
        # Skip generic misc_feature if identical coordinates already covered by D-loop/CDS/rRNA
        if feat.feature_type == "misc_feature" and any(
            (ft, feat.start, feat.end, feat.strand) in seen for ft in ("CDS", "rRNA", "tRNA", "D-loop")
        ):
            continue
        seen.add(key)
        result.append(feat)
    result.sort(key=lambda f: (f.start, f.end))
    return result


def parse_fasta_text(text: str) -> GenomeRecord:
    """Parse a FASTA text string (taking the first record) into a GenomeRecord."""
    header = ""
    seq_lines: List[str] = []
    in_record = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if in_record:
                break
            header = line[1:].strip()
            in_record = True
        elif in_record:
            seq_lines.append(line)

    sequence = _clean_sequence("".join(seq_lines))
    if not sequence:
        raise ValueError("No nucleotide sequence found in FASTA input.")

    parts = header.split(None, 1)
    rec_id = parts[0] if parts else "mtDNA"
    desc = parts[1] if len(parts) > 1 else rec_id
    m_org = _FASTA_ORG_RE.search(header)
    clean_org = clean_species_name(m_org.group(1)) if m_org else ""
    clean_name = clean_org or clean_species_name(rec_id) or rec_id
    return GenomeRecord(
        record_id=rec_id,
        name=clean_name,
        description=desc,
        sequence=sequence,
        topology="circular",
        organism=clean_org,
        accession=rec_id,
        genetic_code=2,
        features=[],
        source_format="fasta",
    )


def parse_gff3_text(text: str) -> List[GeneFeature]:
    """Parse a GFF3 text string into a list of GeneFeature objects."""
    features: List[GeneFeature] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if line == "##FASTA":
                break
            continue
        cols = line.split("\t")
        if len(cols) < 9:
            continue
        ftype_raw = cols[2].strip()
        ftype = _GFF_TYPE_MAP.get(ftype_raw.lower())
        if not ftype:
            continue
        try:
            start = int(cols[3])
            end = int(cols[4])
        except ValueError:
            continue
        strand = -1 if cols[6].strip() == "-" else 1
        attr_str = cols[8]
        attrs: Dict[str, str] = {}
        for item in attr_str.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                attrs[k.strip().lower()] = urllib.parse.unquote(v.strip())

        qualifiers = {
            "gene": attrs.get("gene") or attrs.get("name") or "",
            "product": attrs.get("product") or attrs.get("description") or "",
            "note": attrs.get("note") or "",
            "locus_tag": attrs.get("locus_tag") or attrs.get("id") or "",
        }
        name = _normalize_feature_name(ftype, qualifiers, len(features) + 1)
        features.append(
            GeneFeature(
                name=name,
                feature_type=ftype,
                start=start,
                end=end,
                strand=strand,
                product=qualifiers["product"],
                gene_id=qualifiers["gene"],
                locus_tag=qualifiers["locus_tag"],
                segments=[(start, end)],
                qualifiers=qualifiers,
            )
        )
    return _deduplicate_features(features)


def load_genome(
    input_path: str | Path,
    gff_path: Optional[str | Path] = None,
) -> GenomeRecord:
    """Auto-detect format (GenBank or FASTA) and optionally attach GFF3 annotations."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    return load_genome_from_text(
        text,
        filename=path.name,
        gff_text=Path(gff_path).read_text(encoding="utf-8", errors="replace") if gff_path else None,
    )


def parse_genbank_records(text: str) -> List[GenomeRecord]:
    """Parse one or more GenBank records from a flatfile string (single or multi-GBK)."""
    clean_text = text.lstrip("\ufeff")
    records: List[GenomeRecord] = []
    chunks = re.split(r"(?m)^//\s*$", clean_text)
    for chunk in chunks:
        if re.search(r"(?m)^LOCUS\s+", chunk) and re.search(r"(?m)^ORIGIN\b", chunk):
            records.append(parse_genbank_text(chunk + "\n//\n"))
    if not records:
        raise ValueError("No valid GenBank records found in input.")
    return records


def parse_fasta_records(text: str) -> List[GenomeRecord]:
    """Parse one or more FASTA records from a text string."""
    records: List[GenomeRecord] = []
    header: Optional[str] = None
    seq_lines: List[str] = []

    def flush() -> None:
        if header is None:
            return
        sequence = _clean_sequence("".join(seq_lines))
        if not sequence:
            return
        parts = header.split(None, 1)
        rec_id = parts[0] if parts else f"mtDNA_{len(records) + 1}"
        desc = parts[1] if len(parts) > 1 else rec_id
        m_org = _FASTA_ORG_RE.search(header)
        clean_org = clean_species_name(m_org.group(1)) if m_org else ""
        clean_name = clean_org or clean_species_name(rec_id) or rec_id
        records.append(
            GenomeRecord(
                record_id=rec_id,
                name=clean_name,
                description=desc,
                sequence=sequence,
                topology="circular",
                organism=clean_org,
                accession=rec_id,
                genetic_code=2,
                features=[],
                source_format="fasta",
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:].strip()
            seq_lines = []
        elif header is not None:
            seq_lines.append(line)
    flush()
    if not records:
        raise ValueError("No nucleotide sequences found in FASTA input.")
    return records


def load_genomes_from_text(
    text: str,
    *,
    filename: str = "",
    gff_text: Optional[str] = None,
) -> List[GenomeRecord]:
    """Parse one or more genome records (single/multi GenBank or FASTA) with optional GFF3 annotations."""
    clean_text = text.lstrip("\ufeff")
    stripped = clean_text.lstrip()
    fname = filename.lower()
    if fname.endswith(".gz"):
        fname = fname[:-3]
    is_gb_ext = fname.endswith((".gb", ".gbk", ".gbff", ".genbank"))
    is_fa_ext = fname.endswith((".fa", ".fasta", ".fna", ".fas"))

    if stripped.startswith("LOCUS") or (is_gb_ext and re.search(r"(?m)^LOCUS\s+", clean_text)) or re.search(
        r"(?m)^LOCUS\s+", stripped[:4096]
    ):
        records = parse_genbank_records(clean_text)
    elif stripped.startswith(">") or is_fa_ext:
        records = parse_fasta_records(clean_text)
    else:
        raise ValueError(
            "Unrecognized genome format. Please provide a GenBank (.gb/.gbk/.gbff) or FASTA (.fa/.fasta) file."
        )

    if gff_text:
        gff_feats = parse_gff3_text(gff_text)
        if gff_feats and records:
            # Attach GFF3 features to the first record (standard single-genome FASTA+GFF3 pairing)
            records[0].features = _deduplicate_features(records[0].features + gff_feats)
            if records[0].source_format == "fasta":
                records[0].source_format = "fasta+gff3"
    return records


def load_genome_from_text(
    text: str,
    *,
    filename: str = "",
    gff_text: Optional[str] = None,
) -> GenomeRecord:
    """Parse genome text (GenBank or FASTA) with optional GFF3 text."""
    return load_genomes_from_text(text, filename=filename, gff_text=gff_text)[0]


_ACCESSION_RE = re.compile(r"^[A-Za-z]{1,6}_?[0-9]{1,12}(?:\.[0-9]{1,4})?$")
MAX_NCBI_RECORD_BYTES = 50 * 1024 * 1024


def fetch_ncbi_genbank(
    accession: str,
    *,
    email: Optional[str] = None,
    timeout: float = 30.0,
    max_bytes: int = MAX_NCBI_RECORD_BYTES,
) -> Tuple[GenomeRecord, str]:
    """Download an annotated mitochondrial genome directly from NCBI Entrez (GenBank format).

    Only a single, well-formed nucleotide accession is accepted (no ID lists or search terms), and the
    download is capped at `max_bytes`, so a chromosome-sized record cannot exhaust the server's memory.
    Returns (GenomeRecord, raw_genbank_text).
    """
    acc = accession.strip()
    if not acc:
        raise ValueError("Accession number cannot be empty.")
    if not _ACCESSION_RE.match(acc):
        raise ValueError(f"'{acc[:40]}' is not a valid NCBI nucleotide accession (e.g. NC_012920.1).")
    query = {
        "db": "nuccore",
        "id": acc,
        "rettype": "gbwithparts",
        "retmode": "text",
        "tool": "SMAUG",
    }
    email = email if email is not None else os.environ.get("NCBI_EMAIL", "")
    if email:
        query["email"] = email
    api_key = os.environ.get("NCBI_API_KEY", "")
    if api_key:
        query["api_key"] = api_key
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": "SMAUG/1.0 (Mitochondrial ORF Finder)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(max_bytes + 1)
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Failed to fetch NCBI accession '{acc}': {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError(
            f"NCBI record '{acc}' is larger than {max_bytes // (1024 * 1024)} MB; "
            "smAUG expects a mitochondrial genome."
        )
    raw = data.decode("utf-8", errors="replace")

    if "LOCUS" not in raw[:500]:
        raise ValueError(
            f"NCBI did not return a valid GenBank record for accession '{acc}'. Check the accession ID."
        )
    return parse_genbank_text(raw), raw
