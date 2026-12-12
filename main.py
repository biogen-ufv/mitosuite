import traceback
from pathlib import Path
import streamlit as st

from common import maintenance, order_hub, workspace

# ==========================================
# 1. Module and Tool Catalog
# ==========================================
MODULE_CATALOG = [
    # --- Analysis Modules ---
    {
        "display_title": "🗺 The One RingMap Annotator",
        "desc": "Mitochondrial genome annotation (The One RingMap): CDS, tRNA, rRNA, control regions, duplicated genes, pseudogenes and frameshifts.",
        "key": "annotation",
        "category": "Analysis Modules",
        "keywords": [
            "annotation",
            "ringmap",
            "ms annotator",
            "control region",
            "pseudogene",
            "frameshift",
            "mitomap",
            "mapping",
            "genbank",
            "cds",
            "trna",
            "rrna",
            "gene prediction",
            "feature table",
            "automated annotation",
        ],
    },
    {
        "display_title": "🧬 SmithHunter (mito small RNAs)",
        "desc": "smithRNAs in small RNA-seq libraries: trimming, mapping on the circular mtDNA, SmithHunter "
                "clusters and filters, tRF/rRF classes, isomiRs, precursor folding, nuclear targets "
                "(RNAhybrid, miRanda) and abundance. Runs in the background.",
        "key": "smithhunter",
        "category": "Analysis Modules",
        "keywords": ["smithrna", "smithhunter", "small rna", "srna-seq", "mirna", "trf", "trna fragment",
                     "rrf", "isomir", "rnahybrid", "miranda", "bowtie2", "cutadapt", "target prediction",
                     "mitochondrial small rna", "retrograde"],
    },
    {
        "display_title": "🐉 smAUG - mito ORFs finder",
        "desc": "Simple Mitochondrial ORF Finder (smAUG): discover hidden ORFs and mitochondrial-derived "
                "peptides (Humanin, MOTS-c, SHLPs), identify exact host genes, run remote NCBI BLAST, "
                "and draw circular & host-gene architecture maps (SVG/PNG).",
        "key": "smaug",
        "category": "Analysis Modules",
        "keywords": ["smaug", "hidden orf", "cryptic orf", "mdp", "micropeptide", "humanin", "mots-c",
                     "shlp", "alternative frame", "antisense orf", "blast", "host gene", "mitochondrial peptide"],
    },
    {
        "display_title": "📋 My Jobs",
        "desc": "All background jobs of this session (The One RingMap, SmithHunter, Mauve, Dfam): state, duration, open results, open by ID.",
        "key": "jobs",
        "category": "Analysis Modules",
        "keywords": ["jobs", "queue", "status", "background", "results", "job id"],
    },
    {
        "display_title": "📑 Mitogenome Report",
        "desc": "One document (HTML, PDF, Excel) with summary, composition, gene order, circular maps, gene tables, tRNA/rRNA structures, RSCU and methods.",
        "key": "report",
        "category": "Analysis Modules",
        "keywords": ["report", "pdf", "summary", "supplementary", "composition", "skew", "gene table",
                     "codon usage", "rscu", "methods", "publication"],
    },
    {
        "display_title": "🌳 Phylogenomics (MitoPhylo)",
        "desc": "Send the workspace genomes to MitoPhylo: MAFFT, partitions, ModelTest-NG, IQ-TREE / MrBayes / BEAST, PhyloCREx.",
        "key": "phylo",
        "category": "Analysis Modules",
        "keywords": ["phylogeny", "phylogenomics", "tree", "iqtree", "mrbayes", "beast", "modeltest",
                     "mitophylo", "partition", "concatenation"],
    },
    {
        "display_title": "🔍 NCBI Taxon Search",
        "desc": "Search SRA and GenBank records by taxon or accession.",
        "key": "mitosearch",
        "category": "Analysis Modules",
        "keywords": [
            "ncbi",
            "search",
            "sra",
            "genbank",
            "accession",
            "taxonomy",
            "taxon",
            "organism",
            "download",
            "bioproject",
        ],
    },
    {
        "display_title": "🧬 Circular Genome Viewer",
        "desc": "Interactive circular genome maps and feature tracks.",
        "key": "viewer",
        "category": "Analysis Modules",
        "keywords": [
            "viewer",
            "circular map",
            "genome visualizer",
            "plot",
            "graphics",
            "feature track",
            "gbk viewer",
        ],
    },
    {
        "display_title": "📊 Feature Extraction & Basic Stats",
        "desc": "Extract features, RSCU, codon usage, neutrality plots, and basic statistics.",
        "key": "basicstats",
        "category": "Analysis Modules",
        "keywords": [
            "basicstats",
            "statistics",
            "stats",
            "rscu",
            "codon usage",
            "neutrality",
            "neutrality plot",
            "gc content",
            "at skew",
            "gc skew",
            "nucleotide composition",
            "length",
            "amino acid count",
            "cds extraction",
            "codon",
            "summary stats",
        ],
    },
    {
        "display_title": "🔀 Gene Order Analysis",
        "desc": "Comparative mitochondrial gene order analysis and rearrangement.",
        "key": "order",
        "category": "Analysis Modules",
        "keywords": [
            "gene order",
            "synteny",
            "rearrangement",
            "inversion",
            "translocation",
            "gene arrangement",
            "comparison",
        ],
    },
    {
        "display_title": "🧬 Nucleotide Diversity & Selection",
        "desc": "Per-gene π, K2P, variable/informative sites, dN/dS and sliding-window π; alignments and partitions for phylogenetics.",
        "key": "diversity",
        "category": "Analysis Modules",
        "keywords": ["nucleotide diversity", "pi", "sliding window", "dn/ds", "ka/ks", "selection", "k2p",
                     "distance", "marker", "hotspot", "alignment", "partition", "concatenated", "mafft"],
    },
    {
        "display_title": "🧩 Mauve Alignment",
        "desc": "Multiple genome alignment using Mauve to identify collinear blocks.",
        "key": "mauve",
        "category": "Analysis Modules",
        "keywords": [
            "mauve",
            "alignment",
            "multiple genome alignment",
            "lcb",
            "locally collinear blocks",
            "synteny",
            "rearrangements",
        ],
    },
    {
        "display_title": "🔄 CREx Analysis",
        "desc": "Gene order rearrangements: exact DCJ distance and tree, plus a heuristic pairwise scenario (inversions, transpositions).",
        "key": "crexlike",
        "category": "Analysis Modules",
        "keywords": [
            "crex",
            "common intervals",
            "rearrangement",
            "reversals",
            "transpositions",
            "inversions",
            "translocations",
        ],
    },
    {
        "display_title": "🎯 qGO Analysis",
        "desc": "qGO scores of gene organization diversity (Shi et al. 2024) and gene order type statistics.",
        "key": "qgo",
        "category": "Analysis Modules",
        "keywords": [
            "qgo",
            "quantitative gene order",
            "distance matrix",
            "rearrangement distance",
        ],
    },
    {
        "display_title": "📐 qMGR Analysis",
        "desc": "qMGR rearrangement scores RS and gene frequencies RF (Zhang et al. 2020).",
        "key": "qmgr",
        "category": "Analysis Modules",
        "keywords": [
            "qmgr",
            "quantitative mitochondrial genome rearrangement",
            "breakpoint distance",
            "matrix",
        ],
    },
    {
        "display_title": "🧬 tRNA Structural Analysis",
        "desc": "Cloverleaf folding, consensus 2D structure drawing, LocARNA structural alignment & dendrogram, and publication-ready single-page / per-species supplementary PDF plates.",
        "key": "trna",
        "category": "Analysis Modules",
        "keywords": [
            "trna",
            "transfer rna",
            "cloverleaf",
            "secondary structure",
            "consensus",
            "locarna",
            "dendrogram",
            "supplement",
            "pdf",
            "anticodon",
            "trnascan",
        ],
    },
    {
        "display_title": "🧬 rRNA Structural Analysis",
        "desc": "12S & 16S rRNA 2D folding, consensus structure drawing, LocARNA structural alignment & dendrogram, publication supplementary PDF plates, and functional integrity scoring.",
        "key": "rrna",
        "category": "Analysis Modules",
        "keywords": [
            "rrna",
            "ribosomal rna",
            "12s",
            "16s",
            "secondary structure",
            "consensus",
            "locarna",
            "dendrogram",
            "supplement",
            "pdf",
            "rRNA alignment",
        ],
    },
    {
        "display_title": "📏 Spacers and Overlaps",
        "desc": "Analyze intergenic spacers and gene overlap regions across genomes.",
        "key": "spacer",
        "category": "Analysis Modules",
        "keywords": [
            "spacers",
            "overlaps",
            "intergenic regions",
            "gene overlaps",
            "non-coding",
            "gene boundaries",
        ],
    },
    {
        "display_title": "🔁 TRF Analysis",
        "desc": "Tandem Repeat Finder analysis for microsatellites and repeat motifs.",
        "key": "trf",
        "category": "Analysis Modules",
        "keywords": [
            "trf",
            "tandem repeat finder",
            "microsatellites",
            "repeat motif",
            "copy number",
        ],
    },
    {
        "display_title": "🔁 Repeats Analysis",
        "desc": "Identify internal, direct, inverted, and genomic repeats.",
        "key": "repeats",
        "category": "Analysis Modules",
        "keywords": [
            "repeats",
            "genomic repeats",
            "direct repeats",
            "inverted repeats",
            "palindromes",
        ],
    },
    {
        "display_title": "🧪 Protein Extraction",
        "desc": "Extract amino acid protein sequences translated from CDS.",
        "key": "protein",
        "category": "Analysis Modules",
        "keywords": [
            "protein",
            "amino acid",
            "cds translation",
            "genetic code",
            "fasta export",
            "extraction",
        ],
    },
    {
        "display_title": "🔍 RepBase Search",
        "desc": "Identify transposable elements and repeat masks with RepBase.",
        "key": "repbase",
        "category": "Analysis Modules",
        "keywords": [
            "repbase",
            "repeatmasker",
            "transposable elements",
            "repetitive dna",
        ],
    },
    {
        "display_title": "🌐 Dfam Search",
        "desc": "Map repetitive elements and transposons using Dfam Profile HMMs.",
        "key": "dfam",
        "category": "Analysis Modules",
        "keywords": [
            "dfam",
            "hmm",
            "transposons",
            "repeat families",
            "mobile elements",
        ],
    },
    {
        "display_title": "🧬 MitoSNP Analysis",
        "desc": "Identify, classify, and analyze mitochondrial single nucleotide polymorphisms.",
        "key": "snp",
        "category": "Analysis Modules",
        "keywords": [
            "snp",
            "mitosnp",
            "variant calling",
            "single nucleotide polymorphism",
            "transitions",
            "transversions",
            "mutations",
        ],
    },
    {
        "display_title": "🔬 MitoMap Mutation Comparison",
        "desc": "Compare identified variants against MitoMap and ClinVar databases.",
        "key": "mitomap",
        "category": "Analysis Modules",
        "keywords": [
            "mitomap",
            "clinvar",
            "mutations",
            "pathogenic variants",
            "disease associations",
            "human mtdna",
        ],
    },
    {
        "display_title": "🌍 Geographic Origin",
        "desc": "Phylogeographic origin mapping and spatial sample distribution.",
        "key": "geo",
        "category": "Analysis Modules",
        "keywords": [
            "geographic origin",
            "geo",
            "phylogeography",
            "country distribution",
            "map",
            "sampling location",
        ],
    },
    {
        "display_title": "🕸️ MitoHaplo Haplotype Networks",
        "desc": "Haplotype networks (median-joining, TCS-like, MSN, MST) and population statistics "
                "(Hd, π, Tajima's D, Fst) from complete or partial mitochondrial sequences.",
        "key": "haplo",
        "category": "Analysis Modules",
        "keywords": ["haplotype", "haplotype network", "median-joining", "mjn", "tcs", "popart",
                     "minimum spanning network", "population genetics", "fst", "tajima", "hd",
                     "mismatch", "phylogeography", "mitohaplo"],
    },
    {
        "display_title": "✂️ MitoRFLP Marker Design",
        "desc": "PCR-RFLP markers for species identification: diagnostic restriction sites, conserved "
                "primers, virtual digests and gels (REBASE enzymes), site matrix and dendrogram.",
        "key": "rflp",
        "category": "Analysis Modules",
        "keywords": ["rflp", "pcr-rflp", "restriction enzyme", "restriction site", "digest", "primer",
                     "species identification", "diagnostic marker", "gel", "rebase", "mitorflp"],
    },
    {
        "display_title": "🧬 Species Delimitation (ASAP · ABGD · mPTP)",
        "desc": "Are these sequences one species or several? Molecular OTUs from a barcode marker with ASAP, "
                "ABGD, mPTP/PTP (Bayesian support) and threshold clustering, their agreement for any two "
                "sequences, K2P distances, the barcode gap and SPART export.",
        "key": "delimit",
        "category": "Analysis Modules",
        "keywords": ["species delimitation", "otu", "motu", "asap", "abgd", "mptp", "ptp", "barcode gap",
                     "same species", "cryptic species", "dna barcoding", "coi", "cox1", "k2p", "bptp", "jmotu",
                     "threshold", "spart", "limes", "match ratio"],
    },
    # --- Tools ---
    {
        "display_title": "🧹 MitoFilter Quality",
        "desc": "Dataset quality control, length filtering, and Ns removal.",
        "key": "mitofilter",
        "category": "Tools",
        "keywords": [
            "mitofilter",
            "quality control",
            "qc",
            "filtering",
            "ns content",
            "length cutoff",
            "clean sequences",
        ],
    },
    {
        "display_title": "🛠 Genome Standardizer",
        "desc": "Standardize start positions and orientation (e.g. tRNA-Phe alignment).",
        "key": "uniformization",
        "category": "Tools",
        "keywords": [
            "genome standardizer",
            "uniformization",
            "start position",
            "trna-phe",
            "orientation",
            "strand alignment",
        ],
    },
    {
        "display_title": "🏷 FASTA Header Normalizer",
        "desc": "Clean, format, and normalize FASTA sequence headers.",
        "key": "header_cleaner",
        "category": "Tools",
        "keywords": [
            "header cleaner",
            "fasta header",
            "header normalizer",
            "sanitization",
            "accession",
        ],
    },
    {
        "display_title": "🏷 Organism Name Fixer",
        "desc": "Fix missing or invalid ORGANISM fields using NCBI accession lookup.",
        "key": "species",
        "category": "Tools",
        "keywords": [
            "organism name fixer",
            "species name",
            "ncbi taxonomy",
            "accession mapping",
            "organism lookup",
        ],
    },
    {
        "display_title": "🔀 File Merger",
        "desc": "Merge multiple FASTA or GBK files into single unified datasets.",
        "key": "merge",
        "category": "Tools",
        "keywords": [
            "file merger",
            "merge fasta",
            "merge gbk",
            "combine files",
            "concatenate",
        ],
    },
    {
        "display_title": "🔄 GFF / GBK Converter",
        "desc": "Convert between GFF3, GenBank (GBK), and FASTA formats.",
        "key": "gff_converter",
        "category": "Tools",
        "keywords": [
            "gff converter",
            "gbk converter",
            "gff3",
            "genbank conversion",
            "format converter",
            "feature table conversion",
        ],
    },
    {
        "display_title": "🔄 Circular Sequence Reorienter",
        "desc": "Reorient and rotate circular genomes to custom start coordinates.",
        "key": "reorder",
        "category": "Tools",
        "keywords": [
            "reorienter",
            "circular sequence shift",
            "custom start",
            "rotation",
            "reorder",
        ],
    },
    {
        "display_title": "🧬 GBK Multi-FASTA Extractor",
        "desc": "Extract features (CDS, tRNA, rRNA) from multi-GBK files into FASTA.",
        "key": "extract",
        "category": "Tools",
        "keywords": [
            "multi-fasta extractor",
            "gbk extractor",
            "feature extraction",
            "cds extractor",
            "gene extractor",
        ],
    },
    {
        "display_title": "🗑 Multi-GBK Sequence Remover",
        "desc": "Remove specific unwanted sequences or contaminants from GBK datasets.",
        "key": "removegbk",
        "category": "Tools",
        "keywords": [
            "sequence remover",
            "filter gbk",
            "remove contaminants",
            "exclude sequence",
        ],
    },
    {
        "display_title": "📄 TBL Feature Table Generator",
        "desc": "Generate NCBI 5-column TBL feature tables for GenBank submissions.",
        "key": "tbl",
        "category": "Tools",
        "keywords": [
            "tbl generator",
            "feature table",
            "ncbi 5-column",
            "sequin tbl",
            "genbank submission",
        ],
    },
]

# Hubs: related modules under one sidebar entry, switched with a selector at the top of the page
# (only the chosen module runs; the page keys stay the same, so links and "Open in" keep working).
HUBS = [
    {"key": "hub_stats", "title": "📊 Composition & Evolution",
     "members": ["basicstats", "diversity", "protein", "spacer"]},
    {"key": "hub_order", "title": "🔀 Gene Order & Rearrangements",
     "members": ["order", "crexlike", "qgo", "qmgr", "mauve"]},
    {"key": "hub_rna", "title": "🧬 tRNA & rRNA Structures", "members": ["trna", "rrna"]},
    {"key": "hub_repeats", "title": "🔁 Repeats & Mobile Elements",
     "members": ["repeats", "trf", "repbase", "dfam"]},
    {"key": "hub_variants", "title": "🔬 Variants & Haplogroups",
     "members": ["snp", "haplo", "rflp", "delimit", "mitomap", "geo"]},
]
HUB_OF = {m: h for h in HUBS for m in h["members"]}
SIDEBAR_ANALYSIS = ["mitosearch", "annotation", "phylo", "viewer", "hub_stats", "hub_order", "hub_rna",
                    "smithhunter", "smaug", "hub_repeats", "hub_variants", "report"]


# Helper function to execute module entrypoint safely
def _run_module(module, entrypoints):
    for fn in entrypoints:
        if hasattr(module, fn):
            getattr(module, fn)()
            return
    raise AttributeError(f"Module '{module.__name__}' has no entrypoint among {entrypoints}")

# ==========================================
# Application UI & Main Execution Loop
# ==========================================
@st.cache_resource(show_spinner=False)
def _logo_b64() -> str:
    import base64
    try:
        return base64.b64encode(Path(__file__).with_name("biogen.png").read_bytes()).decode()
    except OSError:
        return ""


def main():
    st.set_page_config(
        page_title="MitoSuite",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main-header {
            font-size: 3.2rem;
            font-weight: 800;
            color: #1E3A8A;
            margin-bottom: 5px;
            line-height: 1.2;
        }
        .sub-header {
            font-size: 1.8rem;
            font-weight: 500;
            color: #374151;
            margin-bottom: 25px;
            line-height: 1.4;
        }
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        .keyword-tag {
            background-color: #E0E7FF;
            color: #3730A3;
            font-size: 0.75rem;
            padding: 2px 8px;
            border-radius: 12px;
            margin-right: 4px;
            display: inline-block;
            margin-top: 4px;
        }
        </style>
    """,
        unsafe_allow_html=True,
    )

    VALID_PAGES = [item["key"] for item in MODULE_CATALOG] + ["home", "about"]
    maintenance.run()          # old The One RingMap jobs / hand-off files, at most once an hour

    if (
        "current_page" not in st.session_state
        or st.session_state["current_page"] not in VALID_PAGES
    ):
        # an e-mail of The One RingMap links to ?job=<id>: open the annotator on that job
        st.session_state["current_page"] = ("annotation" if "job" in st.query_params else
                                            "smithhunter" if "shjob" in st.query_params else
                                            "jobs" if "rqjob" in st.query_params else "home")

    def reset_basicstats_cache():
        keys_to_clear = [
            "all_features",
            "cds_features",
            "species_order_data",
            "max_len",
            "rscu_df",
        ]
        for key in keys_to_clear:
            st.session_state.pop(key, None)

    def navigate_to(page_key):
        if st.session_state["current_page"] != page_key:
            if page_key == "basicstats":
                reset_basicstats_cache()
            st.session_state["current_page"] = page_key
            st.query_params.pop("job", None)   # The One RingMap job selection belongs to the annotator only
            st.query_params.pop("rqjob", None)
            st.query_params.pop("shjob", None)
            st.rerun()

    # --- Sidebar ---
    logo = _logo_b64()
    if logo:                                   # the lab logo opens the lab's site in a new tab
        st.sidebar.markdown(
            f'<a href="https://biogen.crp.ufv.br" target="_blank" rel="noopener noreferrer" '
            f'title="BioGen — Laboratory of Bioinformatics and Genomics (opens in a new tab)">'
            f'<img src="data:image/png;base64,{logo}" alt="BioGen" style="width:100%;border-radius:0.5rem"></a>'
            f'<div style="text-align:center;font-size:0.875rem;color:rgba(49,51,63,0.6);margin-top:0.25rem">'
            f'Laboratory of Bioinformatics and Genomics</div>',
            unsafe_allow_html=True)

    st.sidebar.title("MitoSuite")
    from common.version import __version__ as _mitosuite_version
    st.sidebar.caption(f"Your Complete Mitochondrial Genomics Suite · v{_mitosuite_version}")
    st.sidebar.markdown("---")
    workspace.sidebar_panel()

    def nav_button(label, page_key):
        is_active = st.session_state["current_page"] == page_key
        if st.sidebar.button(
            label,
            use_container_width=True,
            type="primary" if is_active else "secondary",
            key=f"nav_btn_{page_key}",
        ):
            navigate_to(page_key)

    nav_button(next(i["display_title"] for i in MODULE_CATALOG if i["key"] == "jobs"), "jobs")
    nav_button("🏠 Home", "home")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Analysis Modules")
    titles = {i["key"]: i["display_title"] for i in MODULE_CATALOG}
    hubs = {h["key"]: h for h in HUBS}
    for key in SIDEBAR_ANALYSIS:
        if key in hubs:
            h = hubs[key]
            active = st.session_state["current_page"] in h["members"]
            if st.sidebar.button(h["title"], use_container_width=True, key=f"nav_btn_{key}",
                                 type="primary" if active else "secondary"):
                navigate_to(st.session_state.get(f"last_{key}", h["members"][0]))
        else:
            nav_button(titles[key], key)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🛠 Tools")
    for item in MODULE_CATALOG:
        if item["category"] == "Tools":
            nav_button(item["display_title"], item["key"])

    nav_button("ℹ️ About & Citation", "about")
    st.sidebar.markdown("---")
    st.sidebar.info(
        "💡 **Tip:** Search for specific internal features (e.g. statistics, RSCU, alignment, tRNA) on Home."
    )

    # --- Page Router ---
    page = st.session_state["current_page"]
    hub = HUB_OF.get(page)
    if not hub or hub["key"] != "hub_order":
        order_hub.set_inactive()
    if hub:
        st.session_state[f"last_{hub['key']}"] = page
        if hub["key"] == "hub_order":
            order_hub.render_hub_header()
            sel = st.segmented_control(
                hub["title"],
                hub["members"],
                default=page,
                format_func=lambda k: titles[k],
                key=f"seg_{hub['key']}_{page}",
                label_visibility="collapsed",
            )
        else:
            sel = st.segmented_control(
                hub["title"],
                hub["members"],
                default=page,
                format_func=lambda k: titles[k],
                key=f"seg_{hub['key']}_{page}",
            )
        if sel and sel != page:
            navigate_to(sel)

    if page == "home":
        st.markdown(
            '<p class="main-header">🧬 MitoSuite</p>', unsafe_allow_html=True
        )
        st.markdown(
            '<p class="sub-header">Integrated platform for analysis, standardization, and characterization of mitochondrial genomes.</p>',
            unsafe_allow_html=True,
        )
        st.divider()

        search_query = st.text_input(
            "🔍 **Search Analysis Modules, Tools, or Internal Features:**",
            placeholder="Type a keyword (e.g. statistics, RSCU, neutrality, alignment, tRNA, GFF, SNP, repeats...)",
            key="home_search_bar",
        )

        def render_card_grid(items, cols_per_row=3):
            for i in range(0, len(items), cols_per_row):
                cols = st.columns(cols_per_row)
                chunk = items[i : i + cols_per_row]
                for col, item in zip(cols, chunk):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"#### {item['display_title']}")
                            st.write(item["desc"])

                            if item.get("keywords"):
                                tags_html = "".join(
                                    [
                                        f'<span class="keyword-tag">{kw}</span>'
                                        for kw in item["keywords"][:4]
                                    ]
                                )
                                st.markdown(tags_html, unsafe_allow_html=True)
                                st.write("")

                            if st.button(
                                "Access ➔",
                                key=f"card_{item['key']}",
                                use_container_width=True,
                            ):
                                navigate_to(item['key'])

        if search_query.strip():
            q = search_query.strip().lower()
            filtered_items = [
                item
                for item in MODULE_CATALOG
                if q in item["display_title"].lower()
                or q in item["desc"].lower()
                or q in item["key"].lower()
                or any(q in kw.lower() for kw in item["keywords"])
            ]

            st.markdown(f'### 🔎 Search Results for: *"{search_query}"*')
            matching_modules = [
                i for i in filtered_items if i["category"] == "Analysis Modules"
            ]
            matching_tools = [i for i in filtered_items if i["category"] == "Tools"]

            if matching_modules:
                st.markdown("#### 📌 Analysis Modules")
                render_card_grid(matching_modules)

            if matching_tools:
                st.markdown("#### 🛠 Tools")
                render_card_grid(matching_tools)

            if not filtered_items:
                st.info(
                    f"No modules or internal tools found matching '{search_query}'."
                )
        else:
            st.markdown("### 📌 Analysis Modules")
            render_card_grid(
                [
                    i
                    for i in MODULE_CATALOG
                    if i["category"] == "Analysis Modules"
                ]
            )

            st.markdown("---")

            st.markdown("### 🛠 Tools")
            render_card_grid(
                [i for i in MODULE_CATALOG if i["category"] == "Tools"]
            )

    else:
        # Dispatch module rendering
        try:
            if page == "annotation":
                import app_ringmap
                _run_module(app_ringmap, ["main"])

            elif page == "smithhunter":
                import app_smithhunter
                _run_module(app_smithhunter, ["main"])

            elif page == "smaug":
                import app_smaug
                _run_module(app_smaug, ["main"])

            elif page == "report":
                import app_report
                _run_module(app_report, ["main"])
            elif page == "diversity":
                import app_diversity
                _run_module(app_diversity, ["main"])
            elif page == "jobs":
                import app_jobs
                _run_module(app_jobs, ["main"])
            elif page == "phylo":
                import app_phylo
                _run_module(app_phylo, ["main"])
            elif page == "about":
                import app_about
                _run_module(app_about, ["main"])
            elif page == "mitosearch":
                import app_mitosearch
                _run_module(app_mitosearch, ["main", "render_mitosearch_page", "run"])

            elif page == "viewer":
                import app_viewer
                _run_module(app_viewer, ["render_genome_viewer", "main", "run"])

            elif page == "basicstats":
                import app_basicstats
                _run_module(app_basicstats, ["main", "render_basicstats_page", "run"])

            elif page == "order":
                import app_mito_order
                _run_module(app_mito_order, ["main", "render_mito_order_page", "run"])

            elif page == "mauve":
                import app_mauve
                _run_module(app_mauve, ["main", "render_mauve_page", "run"])

            elif page == "crexlike":
                import app_crexlike
                _run_module(app_crexlike, ["main_crex_complete", "main", "run"])

            elif page == "qgo":
                import app_qgo
                _run_module(app_qgo, ["main", "render_qgo_page", "run"])

            elif page == "qmgr":
                import app_qmgr
                _run_module(app_qmgr, ["main", "render_qmgr_page", "run"])

            elif page == "trna":
                import app_trna
                _run_module(app_trna, ["render_trna_module", "main", "run"])

            elif page == "rrna":
                import app_rrna
                _run_module(app_rrna, ["render_mtdna_rrna_module", "main", "run"])

            elif page == "spacer":
                import app_spacer
                _run_module(app_spacer, ["main", "render_spacer_page", "run"])

            elif page == "trf":
                try:
                    import app_trf
                    _run_module(app_trf, ["main", "render_trf_page", "run"])
                except ModuleNotFoundError:
                    from trf import app_trf
                    _run_module(app_trf, ["main", "render_trf_page", "run"])

            elif page == "repeats":
                import app_repeats
                _run_module(app_repeats, ["main", "render_repeats_page", "render_page", "run"])

            elif page == "protein":
                import app_protein
                _run_module(app_protein, ["main", "render_protein_page", "render_page", "run"])

            elif page == "repbase":
                import app_repbase
                _run_module(app_repbase, ["main", "render_repbase_page", "run"])

            elif page == "dfam":
                import app_dfam
                _run_module(app_dfam, ["main", "render_dfam_page", "run"])

            elif page == "snp":
                import app_snp
                _run_module(app_snp, ["main", "render_snp_page", "run"])

            elif page == "haplo":
                import app_haplo
                _run_module(app_haplo, ["main"])

            elif page == "rflp":
                import app_rflp
                _run_module(app_rflp, ["main"])
            elif page == "delimit":
                import app_delimit
                _run_module(app_delimit, ["main"])

            elif page == "mitomap":
                import app_mitomap
                _run_module(app_mitomap, ["main", "render_mitomap_page", "run"])

            elif page == "geo":
                import app_geo
                _run_module(app_geo, ["main", "render_geo_page", "run"])

            elif page == "mitofilter":
                import app_mitofilter
                _run_module(app_mitofilter, ["main", "render_mitofilter_page", "render_page", "run"])

            elif page == "uniformization":
                import app_uniformization
                _run_module(app_uniformization, ["render_uniformization_page", "main", "run"])

            elif page == "header_cleaner":
                import app_header_cleaner
                _run_module(app_header_cleaner, ["render_header_cleaner_page", "main", "run"])

            elif page == "species":
                import app_species
                _run_module(app_species, ["main", "render_species_page", "run"])

            elif page == "merge":
                import app_merge
                _run_module(app_merge, ["main", "render_merge_page", "run"])

            elif page == "gff_converter":
                import gff_module
                _run_module(gff_module, ["render_gff_converter", "main", "run"])

            elif page == "reorder":
                import app_reorder
                _run_module(app_reorder, ["main", "render_reorder_page", "run"])

            elif page == "extract":
                import app_extract
                _run_module(app_extract, ["main", "render_extract_page", "run"])

            elif page == "removegbk":
                import app_removegbk
                _run_module(app_removegbk, ["run", "main", "render_removegbk_page"])

            elif page == "tbl":
                import app_tbl
                _run_module(app_tbl, ["main", "render_tbl_page", "render_page", "run"])

        except Exception as e:
            st.error(f"❌ **Error loading module '{page}':** {e}")
            st.code(traceback.format_exc(), language="python")


if __name__ == "__main__":
    main()
