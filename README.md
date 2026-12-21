# 🧬 MitoSuite

**Integrated web platform for annotation, comparative analysis, standardization, and characterization of mitochondrial genomes.**

Developed by the **Laboratory of Bioinformatics and Genomics (BioGen)**, Universidade Federal de Viçosa (UFV).  

---

## Overview

MitoSuite brings mitochondrial genome workflows together into a single web application (FastAPI server with the PhyloStudio interface) backed by Redis/RQ workers and standard bioinformatics tools. It combines a shared session workspace, background job queue, automated annotation (**The One RingMap**), publication-ready report generation, comparative genomics modules, structural RNA analysis, variant/haplogroup exploration, and sequence curation utilities.

---

## Features & Modules

### Core Workflow & Reporting
| Module | Description |
| :--- | :--- |
| **The One RingMap Annotator** | Circular-aware mitochondrial genome annotation (`ringmap` v1.0.0): protein-coding genes (`miniprot`), consensus tRNA prediction (Infernal + ARAGORN `-mt` + homology), rRNAs (Infernal + BLASTn fallback), control regions, duplicated genes, pseudogenes, frameshifts, and NCBI submission validation (`table2asn`). |
| **Mitogenome Report** | One-click consolidated report (**HTML**, **PDF**, and **Excel**) containing genome summary, nucleotide composition, gene order, circular maps, gene tables, tRNA/rRNA secondary structures, RSCU, and methods. |
| **My Jobs** | Unified tracker for background jobs (The One RingMap, Mauve, Dfam) with live status, duration, and retrieval by Job ID. |
| **NCBI Taxon Search** | Query and retrieve SRA and GenBank records by taxon or accession. |
| **Circular Genome Viewer** | Interactive circular mitogenome maps and feature tracks. |
| **Phylogenomics (MitoPhylo)** | Hand off workspace genomes directly to MitoPhylo (MAFFT, partitioning, ModelTest-NG, IQ-TREE / MrBayes / BEAST, PhyloCREx). |

### Analysis Hubs
- **Composition & Evolution**
  - *Feature Extraction & Basic Stats*: nucleotide composition, AT/GC skew, codon usage, RSCU, and neutrality plots.
  - *Nucleotide Diversity & Selection*: per-gene $\pi$, K2P distance, variable/informative sites, $d_N/d_S$, sliding-window $\pi$, MAFFT alignments, and phylogenetic partitions.
  - *Protein Extraction*: CDS translation across mitochondrial genetic codes, physicochemical profiles, comparative hydropathy plots, and identity matrices.
  - *Spacers and Overlaps*: intergenic spacer and gene-overlap profiling with cross-BLAST comparisons.
- **Gene Order & Rearrangements**
  - *Gene Order Analysis*: comparative mitochondrial gene order visualization and rearrangement summaries.
  - *CREx Analysis*: exact DCJ rearrangement distances and a CREx-inspired heuristic scenario per pair (inversions, transpositions, inverse transpositions; what no single event explains is reported as unresolved, not as a TDRL). Not the CREx common-interval algorithm.
  - *qGO Analysis*: quantitative gene order scoring and distance matrices.
  - *qMGR Analysis*: quantitative mitochondrial genome rearrangement modeling and breakpoint analysis.
  - *Mauve Alignment*: multiple genome alignment and locally collinear blocks (LCBs) via `progressiveMauve`.
- **tRNA & rRNA Structures**
  - *tRNA Structural Analysis*: 2D cloverleaf folding, anticodon identification, and structural annotation.
  - *rRNA Structural Analysis*: 12S and 16S rRNA extraction, secondary-structure folding, alignment, and integrity checks.
- **Repeats & Mobile Elements**
  - *Repeats Analysis*: direct, inverted, and palindromic repeat detection.
  - *TRF Analysis*: microsatellite and tandem repeat detection via Tandem Repeats Finder.
  - *RepBase Search*: repetitive and transposable element masking/search against RepBase.
  - *Dfam Search*: profile HMM search (`nhmmscan`) against Dfam transposable element families.
- **Variants & Haplogroups**
  - *MitoSNP Analysis*: mitochondrial SNP calling, transition/transversion summaries, and classification.
  - *MitoMap Mutation Comparison*: cross-reference variants against curated MitoMap, ClinVar, and ClinGen tables.
  - *Geographic Origin*: haplogroup classification with HaploGrep 3 on PhyloTree Build 17 (whole-path scoring with a quality value), and the regional frequency of the assigned lineage.

### Data Curation & Utility Tools
- **MitoFilter Quality** — filter datasets by sequence length and ambiguous base (`N`) thresholds.
- **Genome Standardizer** — standardize circular start coordinates and strand orientation (e.g., `tRNA-Phe`).
- **FASTA Header Normalizer** — sanitize and format FASTA headers.
- **Organism Name Fixer** — repair missing or inconsistent `ORGANISM` fields via NCBI accession lookup.
- **File Merger** — concatenate multiple FASTA or GenBank files into unified datasets.
- **GFF / GBK Converter** — convert between GFF3, GenBank (`.gbk`), and FASTA formats.
- **Circular Sequence Reorienter** — rotate circular sequences to custom starting coordinates.
- **GBK Multi-FASTA Extractor** — extract CDS, tRNA, and rRNA features from multi-GenBank files.
- **Multi-GBK Sequence Remover** — remove unwanted records or contaminants from multi-GBK files.
- **TBL Feature Table Generator** — generate NCBI 5-column `.tbl` feature tables for GenBank submission.

---

## Quick Start (Docker Compose)

Docker Compose is the recommended way to run MitoSuite, as the `Dockerfile` bundles all required Conda/Bioconda and system bioinformatics tools (`miniprot`, `infernal`, `aragorn`, `tRNAscan-SE`, `ncbi-blast+`, `mmseqs2`, `table2asn`, `mafft`, `muscle`, `hmmer`, `progressiveMauve`, `mitos`, `locarna`, headless Chrome for Plotly/PDF export, and Redis/RQ).

### 1. Clone the repository
```bash
git clone https://github.com/biogen-ufv/mitosuite.git
cd mitosuite
```

### 2. Configure environment variables
Copy the template file and edit SMTP/URL settings if you want e-mail notifications for background jobs:
```bash
cp .env.example .env
```

### 3. Prepare reference databases

Small curated tables (MitoMap, ClinVar, ClinGen, Phylotree haplogroup geography, and the human reference `NC_012920`) are included in `data/`. Large external databases are excluded from Git and should be populated locally before running the corresponding modules:

- **The One RingMap reference databases** (required for *The One RingMap Annotator*):
  ```bash
  # Download MITOS2 reference DBs (Metazoa default; also supports refseq89f, refseq89o)
  bash scripts/ringmap/get_db.sh data/ringmap/db refseq89m

  # Optional: build a curated DB from the latest NCBI RefSeq mitochondrion release
  bash scripts/ringmap/build_refseq_db.sh data/ringmap/db data/ringmap/db/refseq89m
  ```
- **HaploGrep 3 + PhyloTree 17** (haplogroup classification in *Geographic Origin*; MIT): installed in the Docker
  image at build time, nothing to do. Outside Docker, install it with
  `bash scripts/haplogrep/get_haplogrep3.sh data/haplogrep3`.
- **Dfam** (optional, required for *Dfam Search*): place Dfam HMM files under `dfam/`.
- **RepBase** (optional, required for *RepBase Search*): place RepBase files under `data/RepBase31.07.fasta/` and `data/RepBase31.07.embl/`.

> **Note on MitoPhylo handoff:** `docker-compose.yml` mounts `../Mitophylo/data/handoff:/handoff/mitophylo` for optional integration with MitoPhylo. If you are running MitoSuite standalone, create an empty directory or remove that volume line from `docker-compose.yml`.

### 4. Build and launch
```bash
docker compose up -d --build
```

The stack starts three services:
- `app` — FastAPI web application (default bound to `127.0.0.1:8501/mitosuite`)
- `rq_worker` — background job worker listening on `annotation_queue`
- `redis` — internal Redis broker

Open `http://127.0.0.1:8501/mitosuite` in your browser.

---

## The One RingMap CLI

The bundled `ringmap` package can also be invoked directly from the command line (inside the container or an environment with its dependencies installed):

```bash
# Check available external tools and reference databases
python -m ringmap tools

# Annotate one or more mitochondrial genomes
python -m ringmap annotate genome.fa -o ringmap_out/ --db data/ringmap/db/refseq89m --gcode 5 --anchor trnF

# Benchmark against curated GenBank records
python -m ringmap benchmark curated.gbk -o benchmark/ --db data/ringmap/db/refseq89m --workers 4

# Build a custom reference database from NCBI RefSeq .gbff.gz
python -m ringmap build-db mitochondrion.1.genomic.gbff.gz -o data/ringmap/db/refseq_current --cm-from data/ringmap/db/refseq89m --taxon Metazoa
```

---

## Smoke Tests

End-to-end browser smoke tests (using Playwright in headless Chromium) are provided in `tests/smoke/`. After starting the Docker Compose stack:

```bash
# Run across all analysis modules with bundled sample genomes
tests/smoke/run_smoke.sh

# Test specific modules only
tests/smoke/run_smoke.sh qgo report

# Test loading genomes via the shared workspace
tests/smoke/run_smoke.sh --ws=aves5.gb
```

---

## Repository Structure

```text
mitosuite/
├── webui/                  # Web interface: FastAPI server, `st.*` API layer and PhyloStudio front end
├── main.py                 # Module catalog and hubs (shown by webui/shell.py)
├── app_*.py                # Individual module pages (written against the `st.*` API)
├── ringmap/                # The One RingMap mitochondrial annotation engine & CLI
├── common/                 # Shared workspace, job queue, plotting, report & submission utilities
├── core/                   # Core computation helpers (e.g., RSCU)
├── data/                   # Curated reference tables and runtime data directory
├── scripts/ringmap/        # Helper scripts to download/build The One RingMap reference databases
├── tests/smoke/            # Headless Playwright end-to-end smoke tests & test genomes
├── trf/                    # Tandem Repeats Finder module & binary
├── Dockerfile              # Multi-environment Bioconda + Python container image
├── docker-compose.yml      # App, RQ worker, and Redis stack
├── requirements.txt        # Python dependencies
└── .env.example            # Environment variable template
```

---

## Citation

Manuscript in preparation. Until publication, please cite the software through its Zenodo DOI (all versions: [10.5281/zenodo.25167075](https://doi.org/10.5281/zenodo.25167075); each release also has its own DOI on that page):

> Pasa R., Garcia C., Menegidio F., Frehner Kavalco K. (2026). *MitoSuite - A complete tool for mitogenome analysis* (version 1.3.0). Zenodo. https://doi.org/10.5281/zenodo.25167075

GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives the same reference in APA and BibTeX. The annotation engine, **The One RingMap**, is part of MitoSuite and is cited with it.

## License

MitoSuite is released under the [MIT License](LICENSE). Bundled third-party programs (e.g. `trf/trf`, Tandem Repeats Finder) and reference data in `data/` (MITOMAP, ClinVar, PhyloTree) keep their own licenses and terms; please cite them as listed on the About page.

MitoSuite also includes an interactive **About & Citation** page listing the exact detected versions and literature references for all bundled bioinformatics programs (`miniprot`, `Infernal`, `ARAGORN`, `tRNAscan-SE`, `BLAST+`, `MMseqs2`, `table2asn`, `MAFFT`, `MUSCLE`, `ViennaRNA`, `progressiveMauve`, `HMMER/Dfam`, `TRF`, `Biopython`) ready to copy into a Methods section.
