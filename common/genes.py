"""One gene-name normalizer for every MitoSuite module.

The canonical names come from The One RingMap engine (ringmap.genes.normalize: COX1..ND6, rrnS/rrnL,
trnX with trnL1/trnL2/trnS1/trnS2), validated on thousands of RefSeq records. Each module then
shows them in its own convention (e.g. Gene Order uses COI, 12S and one-letter tRNAs).
Before this, Basic Stats and Gene Order had two different normalizers: in Gene Order "CO1",
"nad1" or "NADH dehydrogenase subunit 1" were not recognized, so the same gene annotated with
different conventions counted as different genes.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile

from ringmap import genes as _rg

_ONE_LETTER = set(_rg.AA3)                       # A C D ... Y
_CR = re.compile(r"^(d[-_ ]?loop|control[-_ ]?region|cr\d*|a\+t[-_ ]?rich( region)?)$", re.I)


# Leu/Ser tRNA subtypes. MitoSuite (The One RingMap / MITOS convention), by the codon family read:
#   trnL1 = Leu(CUN), trnL2 = Leu(UUR), trnS1 = Ser(AGN/AGY), trnS2 = Ser(UCN).
# HGNC / NCBI RefSeq vertebrate names number them the other way round:
#   TRNL1 / MT-TL1 = Leu(UUR), TRNL2 = Leu(CUN), TRNS1 = Ser(UCN), TRNS2 = Ser(AGY).
_HGNC_LS = re.compile(r"^(?:TRN|MT-?T)([LS])([12])$")          # case-sensitive: TRNL1, MT-TL1, MTTL1
_HGNC_TO_MS = {("L", "1"): "trnL2", ("L", "2"): "trnL1", ("S", "1"): "trnS2", ("S", "2"): "trnS1"}
LEU_SER = ("trnL", "trnL1", "trnL2", "trnS", "trnS1", "trnS2")


def canonical(name, ftype: str | None = None) -> str:
    """Canonical name (ringmap ALL_GENES, "CR", "Spacer") or the stripped input if unknown."""
    raw = "" if name is None else str(name).strip()
    if not raw or raw.lower() == "nan":
        return ""
    if raw.lower() == "spacer":
        return "Spacer"
    if _CR.match(raw):
        return "CR"
    m = _HGNC_LS.match(raw)
    if m:
        return _HGNC_TO_MS[m.groups()]
    n = _rg.normalize(raw)
    if n == "trnA" and re.match(r"^t-?rna[-_ ]?[a-z]{3}", raw, re.I) and not re.search(r"ala|[gu]ca|tgc|ugc", raw, re.I):
        return raw            # "tRNA-Xaa": the A of "tRNA" is not alanine
    if n in _rg.ALL_GENES or n in ("trnL", "trnS"):
        return n
    # bare one-letter tRNA codes used by gene-order files: "L2", "S1", "A"
    m = re.match(r"^([A-Za-z])([12])?$", raw)
    if m and (ftype or "").lower() in ("trna", "") and m.group(1).upper() in _ONE_LETTER:
        letter, num = m.group(1).upper(), m.group(2)
        return f"trn{letter}{num}" if letter in "LS" and num else f"trn{letter}"
    return raw


ORDER_LABELS = {"COX1": "COI", "COX2": "COII", "COX3": "COIII", "rrnS": "12S", "rrnL": "16S"}


def order_label(name, ftype: str | None = None) -> str:
    """Gene Order convention: COI/COII/COIII, CYTB, ND1.., 12S/16S, CR, one-letter tRNAs
    (L1/L2/S1/S2 when the Leu/Ser subtype is known)."""
    c = name if name in LEU_SER else canonical(name, ftype)
    if c.startswith("trn") and len(c) >= 4:
        return c[3:]
    return ORDER_LABELS.get(c, c)


# Default colours per gene class (shared by Circular Genome Viewer and Gene Order Analysis): the smAUG palette
# (smaug.visualizer.CANONICAL_COLORS, kept equal by tests/test_smaug_improvements.py)
DEFAULT_CLASS_COLORS = {
    "COX": "#059669",     # complex IV, cytochrome c oxidase: green
    "CYTB": "#D97706",    # complex III, cytochrome b: amber
    "ATP": "#7C3AED",     # complex V, ATP synthase: violet
    "ND": "#2563EB",      # complex I, NADH dehydrogenase: blue
    "CDS": "#475569",     # other / unidentified CDS: slate
    "RRNA": "#E11D48",    # rRNA: rose
    "TRNA": "#0891B2",    # tRNA: cyan
    "DLOOP": "#64748B",   # D-loop / control region / OL: grey-blue
    "SPACER": "#b0b0b0",  # intergenic spacers: grey
}


def cds_class_name(name: str) -> str:
    """Gene class of a protein-coding feature from its standardized or display name."""
    u = (name or "").strip().upper()
    if u.startswith(("COX", "CO1", "CO2", "CO3", "COI")):
        return "COX"
    if u in ("CYTB", "COB", "CYB"):
        return "CYTB"
    if u.startswith("ATP"):
        return "ATP"
    if u.startswith(("ND", "NAD")):
        return "ND"
    return "CDS"


_CR_TEXT = re.compile(r"d[-_ ]?loop|control[-_ ]?region|displacement loop", re.I)


def _revcomp(seq: str) -> str:
    return seq.upper().replace("U", "T")[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _subtype_from_anticodon(base: str, anticodon: str) -> str | None:
    """trnL1/trnL2/trnS1/trnS2 from the anticodon (5'->3') of a Leu or Ser tRNA."""
    ac = (anticodon or "").upper().replace("U", "T")
    if len(ac) != 3 or set(ac) - set("ACGT"):
        return None
    codon = _revcomp(ac)
    if base == "trnL":
        return {"CT": "trnL1", "TT": "trnL2"}.get(codon[:2])
    if base == "trnS":
        return "trnS1" if codon[:2] == "AG" else ("trnS2" if codon[:2] == "TC" else None)
    return None


_FAMILY = re.compile(r"\b(CUN|CTN|UUR|TTR|UUA|UUG|TTA|TTG|AGN|AGY|AGR|AGC|AGU|AGT|UCN|TCN)\b", re.I)
_FAMILY_TO = {"CUN": "trnL1", "CTN": "trnL1", "UUR": "trnL2", "TTR": "trnL2", "UUA": "trnL2", "UUG": "trnL2",
              "TTA": "trnL2", "TTG": "trnL2", "AGN": "trnS1", "AGY": "trnS1", "AGR": "trnS1", "AGC": "trnS1",
              "AGU": "trnS1", "AGT": "trnS1", "UCN": "trnS2", "TCN": "trnS2"}
_AC_IN_TEXT = re.compile(r"(?:anticodon\W{0,3}|\()([ACGTU]{3})\)?", re.I)


def leu_ser_subtype(feature, base: str) -> str | None:
    """Leu/Ser subtype from explicit evidence in the qualifiers, most reliable first:
    /anticodon, /codon_recognized, a codon family or anticodon written in gene/product/note
    ("tRNA-Leu (UUR)", "trnL(taa)", "anticodon: TAA"), then a sequence-inferred anticodon
    (/inferred_anticodon, see infer_leu_ser_anticodons). HGNC numbered names are handled by
    canonical(). None if nothing says it."""
    q = feature.qualifiers
    for v in q.get("anticodon", []):
        m = re.search(r"seq:\s*([ACGTUacgtu]{3})", str(v))
        if m:
            sub = _subtype_from_anticodon(base, m.group(1))
            if sub:
                return sub
    for v in q.get("codon_recognized", []):
        sub = _FAMILY_TO.get(str(v).strip().upper())
        if sub and sub.startswith(base):
            return sub
    for k in ("gene", "product", "note", "standard_name", "label"):
        for v in q.get(k, []):
            m = _FAMILY.search(str(v))
            if m:
                sub = _FAMILY_TO.get(m.group(1).upper())
                if sub and sub.startswith(base):
                    return sub
            m = _AC_IN_TEXT.search(str(v))
            if m:
                sub = _subtype_from_anticodon(base, m.group(1))
                if sub:
                    return sub
    for v in q.get("inferred_anticodon", []):
        sub = _subtype_from_anticodon(base, str(v))
        if sub:
            return sub
    return None


def infer_leu_ser_anticodons(record, gcode: int = 5) -> int:
    """For Leu/Ser tRNA features whose subtype is not stated, find the anticodon in the feature's
    own sequence with ARAGORN (-mt) and store it as /inferred_anticodon. Returns how many were
    inferred (0 if ARAGORN is missing or the record has no sequence)."""
    exe = shutil.which("aragorn")
    if not exe:
        return 0
    todo = []
    for f in record.features:
        if f.type != "tRNA" or f.location is None:
            continue
        name = feature_name(f)
        if name in ("trnL", "trnS"):
            todo.append((f, name))
    if not todo:
        return 0
    try:
        seqs = [str(f.extract(record.seq)) for f, _ in todo]
    except Exception:
        return 0
    if not any(seqs):
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=True) as fa:
        for i, sq in enumerate(seqs):
            fa.write(f">t{i}\n{sq}\n")
        fa.flush()
        try:
            out = subprocess.run([exe, "-mt", f"-gc{gcode}", "-l", "-w", fa.name],
                                 capture_output=True, text=True, timeout=60).stdout
        except Exception:
            return 0
    found, cur = {}, None
    for line in out.splitlines():
        if line.startswith(">t"):
            cur = int(line[2:].split()[0])
            continue
        m = re.search(r"tRNA-(Leu|Ser)\s.*\(([acgtu]{3})\)", line)
        if m and cur is not None and cur not in found:
            found[cur] = (m.group(1), m.group(2))
    n = 0
    for i, (f, name) in enumerate(todo):
        if i in found and {"Leu": "trnL", "Ser": "trnS"}[found[i][0]] == name:
            f.qualifiers["inferred_anticodon"] = [found[i][1]]
            n += 1
    return n


def feature_name(feature) -> str:
    """Canonical name of a Biopython SeqFeature: "CR" for D-loop/control region features,
    otherwise canonical() of the first recognizable gene/product/label/note qualifier.
    Leu/Ser tRNAs get their subtype (trnL1/trnL2/trnS1/trnS2, MitoSuite convention) from the
    anticodon / codon family when the feature states it, which overrides the numbering of the
    name (HGNC and MITOS number them differently)."""
    name = _feature_name_raw(feature)
    if name in LEU_SER:
        sub = leu_ser_subtype(feature, name[:4])
        if sub:
            return sub
        if name in ("trnL", "trnS"):
            for v in feature.qualifiers.get("gene_synonym", []):
                c = canonical(v, "trna")
                if c != name and c.startswith(name):
                    return c
    return name


def _feature_name_raw(feature) -> str:
    """Canonical name of a Biopython SeqFeature: "CR" for D-loop/control region features,
    otherwise canonical() of the first recognizable gene/product/label/note qualifier."""
    q = feature.qualifiers
    text = " ".join(str(v) for k in ("gene", "product", "note", "label") for v in q.get(k, []))
    if feature.type == "D-loop" or (feature.type in ("misc_feature", "rep_origin") and _CR_TEXT.search(text)):
        return "CR"
    ftype = {"tRNA": "trna", "rRNA": "rrna", "CDS": "cds"}.get(feature.type, "")
    first = ""
    for k in ("gene", "product", "label", "note"):
        for v in q.get(k, []):
            c = canonical(v, ftype)
            first = first or c
            if c in _rg.ALL_GENES or c in ("trnL", "trnS"):
                return c
    return first
