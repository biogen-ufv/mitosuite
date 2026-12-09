"""
NCBI Genetic Codes Module and Translation Functions.

Supports lookup by official ID or Name and translation of codons/sequences.
"""

from typing import Dict, Union

# -----------------------------------------------------------------------------
# Base Translation Table (NCBI Table 1: Standard)
# -----------------------------------------------------------------------------
STANDARD_CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# -----------------------------------------------------------------------------
# NCBI Genetic Codes Metadata & Table Specific Differences
# -----------------------------------------------------------------------------
_TABLE_DEFINITIONS = {
    1: {"name": "Standard", "diff": {}},
    2: {"name": "Vertebrate Mitochondrial", "diff": {"AGA": "*", "AGG": "*", "ATA": "M", "TGA": "W"}},
    3: {"name": "Yeast Mitochondrial", "diff": {"CTT": "T", "CTC": "T", "CTA": "T", "CTG": "T", "ATA": "M", "TGA": "W"}},
    4: {"name": "Mold, Protozoan, Coelenterate Mitochondrial, Mycoplasma, Spiroplasma", "diff": {"TGA": "W"}},
    5: {"name": "Invertebrate Mitochondrial", "diff": {"AGA": "S", "AGG": "S", "ATA": "M", "TGA": "W"}},
    6: {"name": "Ciliate, Dasycladacean and Hexamita Nuclear", "diff": {"TAA": "Q", "TAG": "Q"}},
    9: {"name": "Echinoderm and Flatworm Mitochondrial", "diff": {"AAA": "N", "AGA": "S", "AGG": "S", "TGA": "W"}},
    10: {"name": "Euplotid Nuclear", "diff": {"TGA": "C"}},
    11: {"name": "Bacterial, Archaeal and Plant Plastid", "diff": {}},
    12: {"name": "Alternative Yeast Nuclear", "diff": {"CTG": "S"}},
    13: {"name": "Ascidian Mitochondrial", "diff": {"AGA": "G", "AGG": "G", "ATA": "M", "TGA": "W"}},
    14: {"name": "Alternative Flatworm Mitochondrial", "diff": {"AAA": "N", "AGA": "S", "AGG": "S", "TAA": "Y", "TGA": "W"}},
    16: {"name": "Chlorophycean Mitochondrial", "diff": {"TAG": "L"}},
    21: {"name": "Trematode Mitochondrial", "diff": {"TGA": "W", "ATA": "M", "AGA": "S", "AGG": "S", "AAA": "N"}},
    22: {"name": "Scenedesmus obliquus Mitochondrial", "diff": {"TCA": "*", "TAG": "L"}},
    23: {"name": "Thraustochytrium Mitochondrial", "diff": {"TTA": "*"}},
    24: {"name": "Rhabdopleuridae Mitochondrial", "diff": {"AGA": "S", "AGG": "K", "TGA": "W"}},
    25: {"name": "Candidate Division SR1 and Gracilibacteria", "diff": {"TGA": "G"}},
    26: {"name": "Pachysolen tannophilus Nuclear", "diff": {"CTG": "A"}},
    27: {"name": "Karyorelict Nuclear", "diff": {"TAA": "Q", "TAG": "Q"}},
    28: {"name": "Condylostoma Nuclear", "diff": {"TAA": "Q", "TAG": "Q", "TGA": "W"}},
    29: {"name": "Mesodinium Nuclear", "diff": {"TAA": "Y", "TAG": "Y"}},
    30: {"name": "Peritrich Nuclear", "diff": {"TAA": "E", "TAG": "E"}},
    31: {"name": "Blastocrithidia Nuclear", "diff": {"TAA": "E", "TAG": "E", "TGA": "W"}},
    33: {"name": "Cephalodiscidae Mitochondrial", "diff": {"TAA": "Y", "AGA": "S", "AGG": "K", "TGA": "W"}},
}


# -----------------------------------------------------------------------------
# Dictionary Construction
# -----------------------------------------------------------------------------
def _build_genetic_codes_dict() -> Dict[int, Dict]:
    """Generates complete genetic code maps indexed by table ID."""
    codes = {}
    for table_id, meta in _TABLE_DEFINITIONS.items():
        table_map = STANDARD_CODON_TABLE.copy()
        table_map.update(meta["diff"])

        codes[table_id] = {
            "id": table_id,
            "name": meta["name"],
            "table": table_map
        }

    return codes


GENETIC_CODES: Dict[int, Dict] = _build_genetic_codes_dict()


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def get_genetic_code(key: Union[int, str] = 1) -> Dict:
    """
    Retrieves genetic code metadata and codon table by ID (e.g. 2 or '2') or Name.
    Defaults to Standard (ID 1) if key is not found.
    """
    lookup_key = str(key).strip().lower()

    # Direct lookup by integer ID
    if isinstance(key, int) and key in GENETIC_CODES:
        return GENETIC_CODES[key]

    if lookup_key.isdigit() and int(lookup_key) in GENETIC_CODES:
        return GENETIC_CODES[int(lookup_key)]

    # Search by Name
    for code_data in GENETIC_CODES.values():
        if code_data["name"].lower() == lookup_key:
            return code_data

    return GENETIC_CODES[1]

