"""Official NCBI Genetic Code tables (focusing on mitochondrial & standard codes).

Zero-dependency implementation covering NCBI translation tables:
  1  - Standard (important for exported mitochondrial peptides like MOTS-c)
  2  - Vertebrate Mitochondrial (default for SMAUG)
  3  - Yeast Mitochondrial
  4  - Mold, Protozoan, and Coelenterate Mitochondrial & Mycoplasma
  5  - Invertebrate Mitochondrial
  9  - Echinoderm and Flatworm Mitochondrial
  13 - Ascidian Mitochondrial
  14 - Alternative Flatworm Mitochondrial
  16 - Chlorophycean Mitochondrial
  21 - Trematode Mitochondrial
  22 - Scenedesmus obliquus Mitochondrial
  23 - Thraustochytrium Mitochondrial
  24 - Rhabdopleuridae Mitochondrial
  33 - Cephalodiscidae Mitochondrial UAA-Tyr

All tables match NCBI Taxonomy Genetic Codes specification exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

_BASES = "TCAG"
_ALL_CODONS: List[str] = [a + b + c for a in _BASES for b in _BASES for c in _BASES]

_COMPLEMENT_TABLE = str.maketrans(
    "ACGTRYKMSWBDHVNacgtrykmswbdhvn",
    "TGCAYRMKSWVHDBNtgcayrmkswvhdbn",
)


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


@dataclass(frozen=True)
class GeneticCodeTable:
    """Represents an NCBI genetic code translation table."""

    table_id: int
    name: str
    aa_string: str  # 64-char NCBI AA string matching Base1=T*16 C*16 A*16 G*16 etc.
    start_string: str  # 64-char NCBI Starts string ('M' for start, '-' otherwise)

    def build_codon_map(self) -> Dict[str, str]:
        return {codon: aa for codon, aa in zip(_ALL_CODONS, self.aa_string)}

    def stop_codons(self) -> Set[str]:
        return {codon for codon, aa in zip(_ALL_CODONS, self.aa_string) if aa == "*"}

    def start_codons(self, include_alternative: bool = True) -> Set[str]:
        if not include_alternative:
            return {"ATG"}
        starts = {
            codon for codon, flag in zip(_ALL_CODONS, self.start_string) if flag == "M"
        }
        starts.add("ATG")
        return starts

    def translate(
        self,
        nt_seq: str,
        *,
        to_stop: bool = False,
        cds_start_met: bool = True,
    ) -> str:
        """Translate a nucleotide sequence (multiple of 3 or truncated to full codons).

        When `cds_start_met=True` and the first codon is an alternative start codon
        in this table, it is translated as 'M' (standard mitochondrial initiation).
        """
        seq = nt_seq.upper().replace("U", "T")
        cmap = self.build_codon_map()
        valid_starts = self.start_codons(include_alternative=True)
        n_codons = len(seq) // 3
        aa_chars: List[str] = []
        for idx in range(n_codons):
            codon = seq[idx * 3 : idx * 3 + 3]
            if idx == 0 and cds_start_met and codon in valid_starts:
                aa_chars.append("M")
                continue
            aa = cmap.get(codon, "X")
            if aa == "*" and to_stop:
                break
            aa_chars.append(aa)
        return "".join(aa_chars)


# NCBI standard 64-codon layout (Base1: T*16 C*16 A*16 G*16; Base2: (T*4 C*4 A*4 G*4)*4; Base3: TCAG*16)
GENETIC_CODES: Dict[int, GeneticCodeTable] = {
    1: GeneticCodeTable(
        table_id=1,
        name="Standard (Nuclear / Cytoplasmic)",
        aa_string="FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="---M------**--*----M---------------M----------------------------",
    ),
    2: GeneticCodeTable(
        table_id=2,
        name="Vertebrate Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG",
        start_string="----------**--------------------MMMM----------**---M------------",
    ),
    3: GeneticCodeTable(
        table_id=3,
        name="Yeast Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWTTTTPPPPHHQQRRRRIIMMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="----------**----------------------MM---------------M------------",
    ),
    4: GeneticCodeTable(
        table_id=4,
        name="Mold, Protozoan, and Coelenterate Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="--MM------**-------M------------MMMM---------------M------------",
    ),
    5: GeneticCodeTable(
        table_id=5,
        name="Invertebrate Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG",
        start_string="---M------**--------------------MMMM---------------M------------",
    ),
    9: GeneticCodeTable(
        table_id=9,
        name="Echinoderm and Flatworm Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
        start_string="----------**-----------------------M---------------M------------",
    ),
    13: GeneticCodeTable(
        table_id=13,
        name="Ascidian Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSGGVVVVAAAADDEEGGGG",
        start_string="---M------**----------------------MM---------------M------------",
    ),
    14: GeneticCodeTable(
        table_id=14,
        name="Alternative Flatworm Mitochondrial",
        aa_string="FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
        start_string="-----------*-----------------------M----------------------------",
    ),
    16: GeneticCodeTable(
        table_id=16,
        name="Chlorophycean Mitochondrial",
        aa_string="FFLLSSSSYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="----------*---*--------------------M----------------------------",
    ),
    21: GeneticCodeTable(
        table_id=21,
        name="Trematode Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
        start_string="----------**-----------------------M---------------M------------",
    ),
    22: GeneticCodeTable(
        table_id=22,
        name="Scenedesmus obliquus Mitochondrial",
        aa_string="FFLLSS*SYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="------*---*---*--------------------M----------------------------",
    ),
    23: GeneticCodeTable(
        table_id=23,
        name="Thraustochytrium Mitochondrial",
        aa_string="FF*LSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        start_string="--*-------**--*-----------------M--M---------------M------------",
    ),
    24: GeneticCodeTable(
        table_id=24,
        name="Rhabdopleuridae Mitochondrial",
        aa_string="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG",
        start_string="---M------**-------M---------------M---------------M------------",
    ),
    33: GeneticCodeTable(
        table_id=33,
        name="Cephalodiscidae Mitochondrial UAA-Tyr",
        aa_string="FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG",
        start_string="---M-------*-------M---------------M---------------M------------",
    ),
}


def get_genetic_code(table_id: int) -> GeneticCodeTable:
    """Fetch a GeneticCodeTable by NCBI table ID."""
    if table_id not in GENETIC_CODES:
        valid = ", ".join(str(k) for k in sorted(GENETIC_CODES))
        raise ValueError(f"Unsupported genetic code table {table_id}. Available: {valid}")
    return GENETIC_CODES[table_id]


def list_genetic_codes() -> List[Tuple[int, str, List[str], List[str]]]:
    """Return summary tuples: (id, name, start_codons, stop_codons)."""
    rows = []
    for tid in sorted(GENETIC_CODES):
        tbl = GENETIC_CODES[tid]
        rows.append(
            (
                tid,
                tbl.name,
                sorted(tbl.start_codons(include_alternative=True)),
                sorted(tbl.stop_codons()),
            )
        )
    return rows
