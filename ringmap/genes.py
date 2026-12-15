"""Gene nomenclature (NCBI/MITOS conventions) and tRNA identity from the anticodon.

Leu/Ser convention (MITOS / invertebrates, used in the output):
    trnL1 = CUN, trnL2 = UUR, trnS1 = AGN, trnS2 = UCN
Note: HGNC/human RefSeq uses the reverse for Leu (TRNL1 = UUR). So when
reading external GenBank files, /anticodon or /codon_recognized always wins
over the name.
"""
from __future__ import annotations

import re

from Bio.Data import CodonTable
from Bio.Seq import Seq

PCGS = ["ATP6", "ATP8", "COX1", "COX2", "COX3", "CYTB",
        "ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"]
EXTRA_PCGS = ["ATP9"]  # fungi/plants; used only if present in the DB

PCG_PRODUCT = {
    "ATP6": "ATP synthase F0 subunit 6", "ATP8": "ATP synthase F0 subunit 8",
    "ATP9": "ATP synthase F0 subunit 9",
    "COX1": "cytochrome c oxidase subunit I", "COX2": "cytochrome c oxidase subunit II",
    "COX3": "cytochrome c oxidase subunit III", "CYTB": "cytochrome b",
    "ND1": "NADH dehydrogenase subunit 1", "ND2": "NADH dehydrogenase subunit 2",
    "ND3": "NADH dehydrogenase subunit 3", "ND4": "NADH dehydrogenase subunit 4",
    "ND4L": "NADH dehydrogenase subunit 4L", "ND5": "NADH dehydrogenase subunit 5",
    "ND6": "NADH dehydrogenase subunit 6",
}
# MITOS DB file name -> canonical name
MITOS_PROT = {"atp6": "ATP6", "atp8": "ATP8", "atp9": "ATP9", "cox1": "COX1", "cox2": "COX2",
              "cox3": "COX3", "cob": "CYTB", "nad1": "ND1", "nad2": "ND2", "nad3": "ND3",
              "nad4": "ND4", "nad4l": "ND4L", "nad5": "ND5", "nad6": "ND6"}

PCG_ALIASES = {
    "COI": "COX1", "COII": "COX2", "COIII": "COX3", "CO1": "COX1", "CO2": "COX2", "CO3": "COX3",
    "COXI": "COX1", "COXII": "COX2", "COXIII": "COX3",
    "COB": "CYTB", "CYB": "CYTB", "CYTOCHROMEB": "CYTB",
    "ATPASE6": "ATP6", "ATPASE8": "ATP8", "ATPASE9": "ATP9",
    "NAD1": "ND1", "NAD2": "ND2", "NAD3": "ND3", "NAD4": "ND4", "NAD4L": "ND4L",
    "NAD5": "ND5", "NAD6": "ND6", "NADH1": "ND1", "NADH2": "ND2", "NADH3": "ND3",
    "NADH4": "ND4", "NADH4L": "ND4L", "NADH5": "ND5", "NADH6": "ND6",
}
for _g, _p in PCG_PRODUCT.items():  # also accepts the product as a name
    PCG_ALIASES[re.sub(r"\W", "", _p.upper())] = _g

RRNAS = {"rrnL": "16S ribosomal RNA", "rrnS": "12S ribosomal RNA"}

AA3 = {"A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe", "G": "Gly", "H": "His",
       "I": "Ile", "K": "Lys", "L": "Leu", "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln",
       "R": "Arg", "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr"}
AA1 = {v.upper(): k for k, v in AA3.items()}
TRNAS = sorted([f"trn{a}" for a in AA3 if a not in "LS"] + ["trnL1", "trnL2", "trnS1", "trnS2"])
CODON_FAMILY = {"trnL1": "CUN", "trnL2": "UUR", "trnS1": "AGN", "trnS2": "UCN"}
FAMILY_TO_TRNA = {"CUN": "trnL1", "UUR": "trnL2", "UUA": "trnL2", "UUG": "trnL2",
                  "AGN": "trnS1", "AGY": "trnS1", "AGR": "trnS1", "AGC": "trnS1", "AGU": "trnS1",
                  "UCN": "trnS2"}

ALL_GENES = PCGS + list(RRNAS) + TRNAS


def gene_type(name: str) -> str:
    if name in RRNAS:
        return "rRNA"
    if name.startswith("trn"):
        return "tRNA"
    if name in PCG_PRODUCT:
        return "CDS"
    return "misc_feature"


def trna_product(name: str) -> str:
    return f"tRNA-{AA3.get(name[3], 'Xxx')}" if name.startswith("trn") and len(name) > 3 else name


def start_codons(gcode: int) -> set[str]:
    return set(CodonTable.unambiguous_dna_by_id[gcode].start_codons)


def stop_codons(gcode: int) -> set[str]:
    return set(CodonTable.unambiguous_dna_by_id[gcode].stop_codons)


def trna_from_anticodon(anticodon: str, gcode: int) -> str | None:
    ac = (anticodon or "").upper().replace("U", "T")
    if len(ac) != 3 or set(ac) - set("ACGT"):
        return None
    codon = str(Seq(ac).reverse_complement())
    aa = CodonTable.unambiguous_dna_by_id[gcode].forward_table.get(codon)
    if aa is None:
        return None
    if aa == "L":
        return "trnL1" if codon.startswith("CT") else "trnL2"
    if aa == "S":
        return "trnS1" if codon.startswith("AG") else "trnS2"
    return f"trn{aa}"


def normalize(name: str, anticodon: str | None = None, codon_recognized: str | None = None,
              gcode: int = 2) -> str:
    """Return the canonical name (ALL_GENES) or the original name if not recognized."""
    raw = (name or "").strip()
    u = raw.upper()

    if not anticodon and re.match(r"^(TRN|T-?RNA|MT-T)", u):
        m = re.search(r"\(([ACGTU]{3})\)", u)
        if m:
            anticodon = m.group(1)
    if anticodon:
        t = trna_from_anticodon(anticodon, gcode)
        if t:
            return t
    if codon_recognized:
        t = FAMILY_TO_TRNA.get(codon_recognized.upper().replace("T", "U").strip())
        if t:
            return t

    if re.search(r"16S|RRNL|\bRNL\b|LARGE SUBUNIT|L-RRNA|RRN16|RNR2|\bLSU\b|^LRRNA", u):
        return "rrnL"
    if re.search(r"12S|RRNS|\bRNS\b|SMALL SUBUNIT|S-RRNA|RRN12|RNR1|\bSSU\b|^SRRNA", u):
        return "rrnS"

    m = re.match(r"^T-?RNA[-_ ]?F?([A-Z]{3})", u)   # F?: tRNA-fMet
    if m and m.group(1) in AA1:
        letter = AA1[m.group(1)]
        if letter in "LS":
            fam = re.search(r"(CUN|UUR|AGN|AGY|AGR|UCN)", u.replace("T", "U"))
            if fam:
                return FAMILY_TO_TRNA[fam.group(1)]
            num = re.search(r"([12])\W*$", u)
            return f"trn{letter}{num.group(1)}" if num else f"trn{letter}"
        return f"trn{letter}"

    # three-letter amino acid after trn, or around "tRNA": trnTrp, trn-Leu(UUR), trnSer2, MT-TTrp,
    # trnfMet, Trp-tRNA, transfer RNA-Trp
    m = (re.match(r"^(?:TRN|MT-?T)[-_ ]?F?([A-Z]{3})(?=[\W\d_]|$)", u)
         or re.match(r"^F?([A-Z]{3})[-_ ]T-?RNA\b", u)
         or re.match(r"^TRANSFER[-_ ]RNA[-_ ]F?([A-Z]{3})(?=[\W\d_]|$)", u))
    if m and m.group(1) in AA1:
        letter = AA1[m.group(1)]
        if letter in "LS":
            fam = re.search(r"(CUN|UUR|AGN|AGY|AGR|UCN)", u.replace("T", "U"))
            if fam:
                return FAMILY_TO_TRNA[fam.group(1)]
            num = re.search(r"([12])\W*$", u)
            return f"trn{letter}{num.group(1)}" if num else f"trn{letter}"
        return f"trn{letter}"

    m = re.match(r"^(?:TRN|MT-T)([A-Z])(\d)?(?=\W|$|\()", u)
    if m:
        letter, num = m.groups()
        if letter in "LS":
            fam = re.search(r"(CUN|UUR|AGN|AGY|AGR|UCN)", u.replace("T", "U"))
            if fam:
                return FAMILY_TO_TRNA[fam.group(1)]
            return f"trn{letter}{num}" if num in ("1", "2") else f"trn{letter}"
        return f"trn{letter}"
    n = re.sub(r"[\s\-_,.()]", "", u)
    if n.startswith("MT") and n[2:] in PCG_ALIASES.keys() | set(PCG_PRODUCT):
        n = n[2:]
    n = PCG_ALIASES.get(n, n)
    return n if n in PCG_PRODUCT else raw


def resolve_trna(names: list[str], anticodon: str | None, codon_recognized: str | None,
                 notes: list[str], gcode: int) -> str | None:
    """Robust tRNA identity for EXTERNAL annotations: the amino acid of the product/name wins;
    the anticodon (qualifier or note such as 'tRNA:Leu-TAA') only decides the Leu/Ser subtype.
    Protects against GenBank files with wrong anticodons and HGNC-vs-MITOS Leu/Ser naming."""
    by_name = None
    for n in names:
        c = normalize(n, gcode=gcode)
        if c.startswith("trn"):
            by_name = c
            break
    if not anticodon:
        for n in names:
            m = re.search(r"\(([ACGTU]{3})\)", n, re.I)
            if m:
                anticodon = m.group(1)
                break
    if not anticodon:
        for n in notes:
            m = re.search(r"(?:tRNA[:-]\w{3}[-(]|\()([ACGTU]{3})\)?", n, re.I)
            if m:
                anticodon = m.group(1)
                break
    by_ac = trna_from_anticodon(anticodon, gcode) if anticodon else None
    by_cr = FAMILY_TO_TRNA.get((codon_recognized or "").upper().replace("T", "U").strip())
    if by_name is None:
        return by_cr or by_ac
    letter = by_name[3]
    if letter in "LS":
        for cand in (by_cr, by_ac):
            if cand and cand[3] == letter:
                return cand
        return by_name if len(by_name) == 5 else f"trn{letter}"
    return by_name


# anticodon (DNA, 5'->3') of each Leu/Ser subtype (MITOS convention: L1=CUN, L2=UUR, S1=AGN, S2=UCN)
_SUBTYPE_AC = {"trnL1": "TAG", "trnL2": "TAA", "trnS1": "(?:TCT|GCT)", "trnS2": "TGA"}


def subtype_from_seq(family: str, seq: str) -> str | None:
    """Leu/Ser subtype of a tRNA sequence whose record has no anticodon: looks for the
    anticodon-loop motif Y-U-<anticodon>-R in the central part of the tRNA. Checked on 20k
    RefSeq tRNAs with a known anticodon: 98.4% right when it decides (89% of the cases)."""
    n = len(seq)
    mid = seq.upper()[int(n * 0.25):int(n * 0.7)]
    hits = {st for st, ac in _SUBTYPE_AC.items()
            if st.startswith(family) and re.search(f"[CT]T{ac}[AG]", mid)}
    return hits.pop() if len(hits) == 1 else None
