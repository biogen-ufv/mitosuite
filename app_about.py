"""ℹ️ About & citation: versions of MitoSuite, The One RingMap and every external program on this server,
with the reference to cite for each (for the Methods section)."""
import re
import shutil
import subprocess

import pandas as pd
import streamlit as st

# program -> (version command, what MitoSuite uses it for, reference)
TOOLS = {
    "miniprot": (["miniprot", "--version"], "The One RingMap: protein-coding genes",
                 "Li H. (2023) Protein-to-genome alignment with miniprot. Bioinformatics 39:btad014."),
    "cmsearch": (["cmsearch", "-h"], "The One RingMap: tRNAs and rRNAs (Infernal)",
                 "Nawrocki EP, Eddy SR (2013) Infernal 1.1: 100-fold faster RNA homology searches. Bioinformatics 29:2933–2935."),
    "cmalign": (["cmalign", "-h"], "tRNA/rRNA secondary structures (Infernal)", "Nawrocki & Eddy 2013 (as above)."),
    "aragorn": (["aragorn", "-h"], "The One RingMap: tRNA detection (-mt mode, ARWEN-equivalent)",
                "Laslett D, Canbäck B (2008) ARWEN: a program to detect tRNA genes in metazoan mitochondrial "
                "nucleotide sequences. Bioinformatics 24:172–175; Laslett & Canbäck (2004) NAR 32:11–16."),
    "tRNAscan-SE": (["tRNAscan-SE", "-h"], "tRNA detection (optional)",
                    "Chan PP et al. (2021) tRNAscan-SE 2.0. Nucleic Acids Res 49:9077–9096."),
    "blastn": (["blastn", "-version"], "The One RingMap rRNA fallback, Spacers cross-BLAST, RepBase",
               "Camacho C et al. (2009) BLAST+: architecture and applications. BMC Bioinformatics 10:421."),
    "mmseqs": (["mmseqs", "version"], "The One RingMap: reference selection",
               "Steinegger M, Söding J (2017) MMseqs2. Nat Biotechnol 35:1026–1028."),
    "table2asn": (["table2asn", "-version"], "GenBank submission (.sqn) and validation", "NCBI table2asn (ncbi.nlm.nih.gov/genbank/table2asn)."),
    "mafft": (["mafft", "--version"], "Alignments (diversity, repeats, conserved blocks)",
              "Katoh K, Standley DM (2013) MAFFT version 7. Mol Biol Evol 30:772–780."),
    "muscle": (["muscle", "-version"], "Alignment fallback", "Edgar RC (2022) MUSCLE5. Nat Commun 13:6968."),
    "RNAfold": (["RNAfold", "--version"], "RNA folding and free energies (ViennaRNA)",
                "Lorenz R et al. (2011) ViennaRNA Package 2.0. Algorithms Mol Biol 6:26."),
    "RNAalifold": (["RNAalifold", "--version"], "Consensus tRNA/rRNA secondary structures (ViennaRNA)",
                   "Bernhart SH, Hofacker IL, Will S, Gruber AR, Stadler PF (2008) RNAalifold: improved consensus "
                   "structure prediction for RNA alignments. BMC Bioinformatics 9:474."),
    "mlocarna": (["mlocarna", "--version"], "Simultaneous tRNA/rRNA structural alignment & dendrogram (LocARNA)",
                 "Will S, Reiche K, Hofacker IL, Stadler PF, Backofen R (2007) Inferring noncoding RNA families "
                 "and classes by means of genome-scale structure-based clustering. PLoS Comput Biol 3:e65; "
                 "Will S et al. (2012) LocARNA-P. RNA 18:900–914."),
    "progressiveMauve": (["progressiveMauve", "--version"], "Mauve alignment",
                         "Darling AE, Mau B, Perna NT (2010) progressiveMauve. PLoS ONE 5:e11147."),
    "nhmmscan": (["nhmmscan", "-h"], "Dfam search (HMMER)",
                 "Wheeler TJ, Eddy SR (2013) nhmmer. Bioinformatics 29:2487–2489; Storer J et al. (2021) "
                 "The Dfam community resource. Mobile DNA 12:2."),
    "trf": (["/app/trf/trf"], "Tandem repeats (TRF)",
            "Benson G (1999) Tandem repeats finder. Nucleic Acids Res 27:573–580."),
    "asap": (["asap", "-h"], "Species delimitation (ASAP)",
             "Puillandre N, Brouillet S, Achaz G (2021) ASAP: assemble species by automatic partitioning. "
             "Mol Ecol Resour 21:609–620."),
    "abgd": (["abgd", "-h"], "Species delimitation (ABGD)",
             "Puillandre N, Lambert A, Brouillet S, Achaz G (2012) ABGD, Automatic Barcode Gap Discovery for "
             "primary species delimitation. Mol Ecol 21:1864–1877."),
    "mptp": (["mptp", "--version"], "Species delimitation (mPTP)",
             "Kapli P, Lutteropp S, Zhang J, Kobert K, Pavlidis P, Stamatakis A, Flouri T (2017) Multi-rate "
             "Poisson tree processes for single-locus species delimitation. Bioinformatics 33:1630–1638."),
    "FastTree": (["FastTree", "-expert"], "ML trees for mPTP (FastTree)",
                 "Price MN, Dehal PS, Arkin AP (2010) FastTree 2. PLoS ONE 5:e9490."),
    "bowtie2": (["bowtie2", "--version"], "SmithHunter: read mapping (Bowtie2)",
                "Langmead B, Salzberg SL (2012) Fast gapped-read alignment with Bowtie 2. Nat Methods 9:357–359."),
    "cutadapt": (["cutadapt", "--version"], "SmithHunter: adapter trimming (Cutadapt)",
                 "Martin M (2011) Cutadapt removes adapter sequences from high-throughput sequencing reads. "
                 "EMBnet.journal 17:10–12."),
    "samtools": (["samtools", "--version"], "SmithHunter: alignments (SAMtools)",
                 "Danecek P et al. (2021) Twelve years of SAMtools and BCFtools. GigaScience 10:giab008."),
    "RNAhybrid": (["RNAhybrid", "-h"], "SmithHunter: target sites (RNAhybrid, RNAcalibrate)",
                  "Rehmsmeier M, Steffen P, Höchsmann M, Giegerich R (2004) Fast and effective prediction of "
                  "microRNA/target duplexes. RNA 10:1507–1517."),
    "miranda": (["miranda", "-v"], "SmithHunter: target sites (miRanda)",
                "Enright AJ et al. (2003) MicroRNA targets in Drosophila. Genome Biol 5:R1. SmithHunter workflow: "
                "Marturano et al. (2024) BMC Bioinformatics."),
}
VER = re.compile(r"(\d+\.\d+(?:\.\d+)?[a-z]?)")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def versions() -> pd.DataFrame:
    rows = []
    for name, (cmd, use, ref) in TOOLS.items():
        exe = cmd[0] if cmd[0].startswith("/") else shutil.which(cmd[0])
        v = "not installed"
        if exe:
            try:
                p = subprocess.run([exe] + cmd[1:], capture_output=True, text=True, timeout=20)
                txt = (p.stdout + p.stderr).strip()
                head = "\n".join(txt.splitlines()[:5])
                m = re.search(re.escape(name) + r"\S*:?\s+v?" + VER.pattern, txt, re.I) or VER.search(head)
                if name == "mmseqs":
                    v = txt.splitlines()[0] if txt else "installed"
                elif name == "progressiveMauve":
                    b = re.search(r"build date (\w+ \d+ \d{4})", txt)
                    v = f"build {b.group(1)}" if b else "installed"
                elif name == "trf":
                    v = "bundled binary"
                else:
                    v = m.group(1) if m else "installed"
            except Exception:
                v = "installed"
        rows.append({"program": name, "version": v, "used for": use, "cite": ref})
    return pd.DataFrame(rows)


def main():
    import Bio
    import ringmap
    from common.version import __version__
    st.title("ℹ️ About & Citation")
    st.markdown(f"""
**MitoSuite {__version__}** — integrated platform for the analysis of mitochondrial genomes, Laboratory of
Bioinformatics and Genomics (BioGen), Universidade Federal de Viçosa.

**The One RingMap {ringmap.__version__}** — the annotation engine of MitoSuite (miniprot for protein-coding genes,
consensus of Infernal/ARWEN/homologous tRNAs, Infernal rRNAs, circular-genome aware).
*Manuscript in preparation; until it is published, cite the software (The One RingMap included) as:*

> Pasa R., Frehner Kavalco K., Garcia C., Menegídio F. B. (2026). *MitoSuite - A complete tool for mitogenome
> analysis* (version {__version__}). Zenodo. https://doi.org/10.5281/zenodo.25167075

*and the programs below. MitoSuite is free software under the MIT License.*

Biopython {Bio.__version__} (Cock et al. 2009, Bioinformatics 25:1422–1423) is used throughout.
""")
    st.subheader("Programs on this server")
    st.caption("Versions detected now on the server; copy them into your Methods section.")
    df = versions()
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("⬇ Versions and references (TSV)", df.to_csv(sep="\t", index=False),
                       "mitosuite_versions.tsv", "text/tab-separated-values", on_click="ignore")
    st.subheader("Reference databases")
    st.markdown("- **The One RingMap references**: curated RefSeq mitochondrial genomes (REVIEWED only, records "
                "annotated by MITOS/MitoZ excluded); Infernal tRNA/rRNA models from MITOS2 (Donath et al. "
                "2019, Nucleic Acids Res 47:10543–10552).\n"
                "- **Dfam** (Storer et al. 2021) for transposable elements; **RepBase** (Bao et al. 2015, "
                "Mobile DNA 6:11) for repeats.")
