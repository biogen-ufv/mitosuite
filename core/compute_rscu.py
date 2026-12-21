import pandas as pd
from collections import defaultdict

def compute_rscu(cds_df: pd.DataFrame, genetic_code_table: dict) -> pd.DataFrame:
    """
    Compute RSCU values for each codon per gene and species.

    cds_df deve ter colunas: 'Species', 'Gene', 'Sequence', 'Codon_start'.
    """
    valid_codons = [c.upper() for c, aa in genetic_code_table.items() if aa != '*']

    def seq_to_codons(seq, start=1):
        s = seq.upper().replace('U', 'T')
        pos = start - 1
        return [s[i:i+3] for i in range(pos, len(s)-2, 3) if len(s[i:i+3]) == 3]

    data_records = []

    try:
        from genetic_codes import GENETIC_CODES
    except ImportError:            # standalone use
        GENETIC_CODES = {}
    default_table = genetic_code_table

    for _, row in cds_df.iterrows():
        # each CDS with its own genetic code (column "Code", from /transl_table), else the default
        try:
            genetic_code_table = GENETIC_CODES[int(row.get('Code'))]['table']
        except (TypeError, ValueError, KeyError):
            genetic_code_table = default_table
        valid_codons = [c.upper() for c, aa in genetic_code_table.items() if aa != '*']
        seq = row['Sequence']
        codon_start = row.get('Codon_start', 1)
        codon_start = int(codon_start) if pd.notna(codon_start) else 1
        species = row['Species']
        gene = row['Gene']

        codons = seq_to_codons(seq, codon_start)
        codon_counts = defaultdict(int)
        for codon in codons:
            if codon in valid_codons:
                codon_counts[codon] += 1

        aa_to_codons = defaultdict(list)
        for codon, aa in genetic_code_table.items():
            if aa != '*':
                aa_to_codons[aa].append(codon.upper())

        aa_totals = {aa: sum(codon_counts.get(codon, 0) for codon in codons)
                     for aa, codons in aa_to_codons.items()}

        for aa, codons in aa_to_codons.items():
            total = aa_totals.get(aa, 0)
            n_codons = len(codons)
            for codon in codons:
                count = codon_counts.get(codon, 0)
                # undefined (NaN) when the amino acid is absent from the gene: 0 would read as
                # "codon avoided" and pull means and Under/Over classes down
                rscu = (count * n_codons / total) if total > 0 else float("nan")
                data_records.append({
                    'Species': species,
                    'Gene': gene,
                    'Codon': codon,
                    'AminoAcid': aa,
                    'Count': count,
                    'Degeneracy': n_codons,
                    'RSCU': rscu
                })

    return pd.DataFrame(data_records)
