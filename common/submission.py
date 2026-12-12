"""GenBank submission package for a job of The One RingMap: submitter template (.sbt), source modifiers per
sequence, table2asn (.sqn + validation + discrepancy report) and plain-language explanations of
the messages. The .sqn goes to NCBI through the Submission Portal (GenBank, "submit .sqn")."""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from Bio import SeqIO
from ringmap import export

MODIFIERS = ["organism", "isolate", "specimen_voucher", "geo_loc_name", "collection_date", "lat_lon",
             "collected_by", "tissue_type", "dev_stage", "sex", "note"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DATE_RE = re.compile(r"^((\d{2}-)?(" + "|".join(MONTHS) + r")-)?\d{4}$|^\d{4}(-\d{2}(-\d{2})?)?$")
LATLON_RE = re.compile(r"^\d{1,2}(\.\d+)? [NS] \d{1,3}(\.\d+)? [EW]$")

# message code -> (what it means, how to fix) ; matched as substrings of the [CODE]
EXPLAIN = {
    "NoTaxonID": ("The organism name was not found in the NCBI Taxonomy.",
                  "Use the exact scientific name (check at ncbi.nlm.nih.gov/taxonomy). For an undescribed "
                  "species use 'Genus sp. XYZ' with a unique code; NCBI will create the taxon."),
    "TaxonomyLookupProblem": ("The organism name is ambiguous or unknown to NCBI Taxonomy.",
                              "Correct the organism column (genus + species)."),
    "BadOrgMod": ("A source modifier has an invalid value.", "Check the source table."),
    "NoPubFound": ("No reference (publication) in the record.",
                   "Fill the reference title and authors in the submitter form."),
    "MissingPubRequirement": ("No submission citation.", "Fill the submitter form (it creates the .sbt)."),
    "BadCountryCode": ("geo_loc_name is not in NCBI format.",
                       "Use 'Country: region, locality', with a country from the INSDC list, e.g. "
                       "'Brazil: Minas Gerais, Vicosa'."),
    "BadCollectionDate": ("collection_date format not accepted.", "Use DD-Mon-YYYY, Mon-YYYY, YYYY or YYYY-MM-DD."),
    "LatLon": ("lat_lon is malformed or does not fall in geo_loc_name.",
               "Decimal degrees with hemisphere: '20.75 S 42.88 W'."),
    "InternalStop": ("A protein-coding gene has a stop codon inside it.",
                     "Check the genetic code of the job and the reading frame (possible sequencing "
                     "error / frameshift). The One RingMap flags these in the QC table."),
    "MisMatchAA": ("The translation does not match the coding sequence.", "Usually a wrong genetic code."),
    "NoStop": ("CDS without a stop codon.",
               "Mitochondrial genes often end in T or TA completed by polyadenylation; The One RingMap writes "
               "/transl_except for those. Otherwise the gene may be truncated."),
    "StartCodon": ("Unusual start codon.", "Accepted in mitochondria (ATT, ATA, GTG...); check the CDS start."),
    "PartialProblem": ("Partial-feature ends are inconsistent.", "Check genes at sequence ends (linear genomes)."),
    "HighNContent": ("Many N's in the sequence.", "Gaps should be resolved or annotated as assembly_gap."),
    "FeatureCrossesGap": ("A feature crosses a gap of N's.", "Check the assembly around the gap."),
    "TerminalNs": ("The sequence starts or ends with N's.", "Trim terminal N's."),
    "OVERLAPPING_GENES": ("Genes overlap.", "Usual in mtDNA (ATP8/ATP6, ND4L/ND4); review only long overlaps."),
    "SHORT_RRNA": ("rRNA shorter than expected.", "Check the rRNA boundaries."),
    "RNA_NO_PRODUCT": ("RNA feature without a product.", "Add the product name."),
    "CHECK_RNA_PRODUCTS_AND_COMMENTS": ("NCBI asks to review an rRNA/tRNA product name (it lists "
                                        "'16S ribosomal RNA' among phrases to check).",
                                        "For mitochondrial rRNAs '12S/16S ribosomal RNA' is the accepted name: "
                                        "no action needed."),
    "AUTODEF_USER_OBJECT": ("The DEFINITION line was built by table2asn.", "No action needed: check it in the .gbf."),
    "SOURCE_QUALS": ("A source modifier is missing in some sequences or repeated.",
                     "Fill the column for every sequence (values such as isolate should be unique)."),
    "SUSPECT_PRODUCT_NAMES": ("Unusual product name.", "Use the standard names (The One RingMap already does)."),
}


def ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().replace('"', "'").strip()


def _name_block(first: str, last: str, middle: str = "") -> str:
    ini = "".join(p[0] + "." for p in (first + " " + middle).split() if p)
    return (f'name name {{ last "{ascii(last)}", first "{ascii(first)}", middle "{ascii(middle)}", '
            f'initials "{ini}", suffix "", title "" }}')


def _authors(names: list[tuple[str, str]]) -> str:
    return "names std { " + ", ".join("{ " + _name_block(f, l) + " }" for f, l in names) + " }"


def parse_authors(text: str) -> list[tuple[str, str]]:
    """'Silva, Ana B.; Souza, Joao' or one per line -> [(first, last)]."""
    out = []
    for a in re.split(r"[;\n]+", text or ""):
        a = a.strip()
        if not a:
            continue
        if "," in a:
            last, first = [x.strip() for x in a.split(",", 1)]
        else:
            parts = a.split()
            first, last = " ".join(parts[:-1]), parts[-1]
        out.append((first, last))
    return out


def sbt(sub: dict) -> str:
    """NCBI submission template (Submit-block + unpublished reference), ASCII only."""
    affil = (f'affil std {{ affil "{ascii(sub["institution"])}", div "{ascii(sub["department"])}", '
             f'city "{ascii(sub["city"])}", sub "{ascii(sub["state"])}", country "{ascii(sub["country"])}", '
             f'street "{ascii(sub["street"])}", email "{ascii(sub["email"])}", '
             f'postal-code "{ascii(sub["postal_code"])}" }}')
    authors = parse_authors(sub["authors"])
    return (
        "Submit-block ::= {\n"
        f"  contact {{ contact {{ {_name_block(sub['contact_first'], sub['contact_last'])}, {affil} }} }},\n"
        f"  cit {{ authors {{ {_authors(authors)}, {affil} }} }},\n"
        "  subtype new\n}\n"
        "Seqdesc ::= pub { pub { gen { cit \"unpublished\", authors { "
        f"{_authors(authors)} }}, title \"{ascii(sub['title'])}\" }} }} }}\n")


def check_sources(df: pd.DataFrame) -> list[str]:
    msgs = []
    for _, r in df.iterrows():
        sid = r["ID"]
        org = str(r.get("organism", "")).strip()
        if not org or org.lower().startswith("unknown"):
            msgs.append(f"{sid}: organism is required (scientific name).")
        d = str(r.get("collection_date", "") or "").strip()
        if d and not DATE_RE.match(d):
            msgs.append(f"{sid}: collection_date '{d}' — use DD-Mon-YYYY, Mon-YYYY, YYYY or YYYY-MM-DD.")
        ll = str(r.get("lat_lon", "") or "").strip()
        if ll and not LATLON_RE.match(ll):
            msgs.append(f"{sid}: lat_lon '{ll}' — use e.g. '20.75 S 42.88 W'.")
        g = str(r.get("geo_loc_name", "") or "").strip()
        if g and ":" not in g and "," in g:
            msgs.append(f"{sid}: geo_loc_name '{g}' — use 'Country: region, locality'.")
        if not (str(r.get("isolate", "") or "").strip() or str(r.get("specimen_voucher", "") or "").strip()):
            msgs.append(f"{sid}: give an isolate or a specimen_voucher (NCBI asks for one to tell "
                        "records of the same species apart).")
    return msgs


def _defline(sid: str, row: dict, gcode: int, circular: bool) -> str:
    mods = {k: ascii(row.get(k, "")) for k in MODIFIERS if str(row.get(k, "") or "").strip()}
    mods.update({"location": "mitochondrion", "mgcode": str(gcode), "moltype": "genomic DNA",
                 "topology": "circular" if circular else "linear",
                 "completeness": "complete" if circular else "partial"})
    return f">{sid} " + " ".join(f"[{k}={v}]" for k, v in mods.items())


def build(job_dir: Path, sources: pd.DataFrame, sub: dict, gcode: int, circular: bool,
          lookup: bool = True) -> dict:
    """Runs table2asn on all sequences of the job; returns paths and parsed messages."""
    exe = shutil.which("table2asn")
    wd = job_dir / "submission"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    rows = sources.set_index("ID").to_dict("index")
    fsa, tbl = [], []
    for sid in sources["ID"]:
        rd = job_dir / "results" / sid
        rec = SeqIO.read(str(rd / f"{sid}.fasta"), "fasta")
        s = str(rec.seq)
        fsa.append(_defline(sid, rows[sid], gcode, circular) + "\n"
                   + "\n".join(s[i:i + 70] for i in range(0, len(s), 70)))
        tbl.append((rd / f"{sid}.tbl").read_text())
    stem = "submission"
    (wd / f"{stem}.fsa").write_text("\n".join(fsa) + "\n")
    (wd / f"{stem}.tbl").write_text("".join(tbl))
    (wd / "template.sbt").write_text(sbt(sub))
    (wd / "submitter.json").write_text(json.dumps(sub, indent=1))
    sources.to_csv(wd / "source_modifiers.tsv", sep="\t", index=False)
    if not exe:
        return {"error": "table2asn not found", "dir": wd}
    cmd = [exe, "-i", str(wd / f"{stem}.fsa"), "-f", str(wd / f"{stem}.tbl"), "-t", str(wd / "template.sbt"),
           "-o", str(wd / f"{stem}.sqn"), "-a", "s", "-V", "vb", "-Z"] + (["-T"] if lookup else [])
    p = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, timeout=900)
    (wd / "table2asn.log").write_text(p.stdout + p.stderr)
    return {"dir": wd, "messages": parse_val(wd / f"{stem}.val"), "discrepancies": parse_dr(wd / f"{stem}.dr"),
            "sqn": (wd / f"{stem}.sqn") if (wd / f"{stem}.sqn").exists() else None,
            "log": (p.stderr or "")[-2000:]}


VAL_RE = re.compile(r"^(Info|Warning|Error|Reject|Fatal): valid \[([^\]]+)\] (.*)$")


def explain(code: str) -> tuple[str, str]:
    for k, v in EXPLAIN.items():
        if k.lower() in code.lower():
            return v
    return ("", "")


def parse_val(path: Path) -> pd.DataFrame:
    rows = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = VAL_RE.match(line.strip())
            if m:
                sev, code, msg = m.groups()
                seq = re.search(r"lcl\|([^\s:]+)", msg)
                what, fix = explain(code)
                rows.append({"severity": sev, "code": code, "sequence": seq.group(1) if seq else "",
                             "message": msg.split(" FEATURE:")[0].split(" DESCRIPTOR:")[0].split(" BIOSEQ")[0][:300],
                             "meaning": what, "how to fix": fix})
    return pd.DataFrame(rows, columns=["severity", "code", "sequence", "message", "meaning", "how to fix"])


INFO_TESTS = {"COUNT_NUCLEOTIDES", "FEATURE_COUNT", "DUP_DEFLINE", "COUNT_PROTEINS"}


def parse_dr(path: Path) -> pd.DataFrame:
    """Summary section of the discrepancy report, without the purely informational tests."""
    rows = []
    if path.exists():
        text = path.read_text(errors="replace").split("Detailed Report")[0]
        for line in text.splitlines():
            m = re.match(r"^(FATAL: )?([A-Z_]{4,}):\s*(.*)$", line.strip())
            if not m or m.group(2) in INFO_TESTS:
                continue
            if m.group(2) == "SOURCE_QUALS" and "all present, all unique" in m.group(3):
                continue
            what, fix = explain(m.group(2))
            rows.append({"fatal": bool(m.group(1)), "test": m.group(2), "finding": m.group(3)[:300],
                         "meaning": what, "how to fix": fix})
    return pd.DataFrame(rows, columns=["fatal", "test", "finding", "meaning", "how to fix"])


def package(wd: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(wd.iterdir()):
            if p.is_file():
                z.write(p, p.name)
        z.writestr("HOW_TO_SUBMIT.txt", HOWTO)
    return buf.getvalue()


HOWTO = """GenBank submission package (MitoSuite / The One RingMap)

submission.sqn          the file NCBI receives
template.sbt            submitter and reference (re-usable: load submitter.json in MitoSuite)
submission.fsa/.tbl     sequences with source modifiers / feature tables (table2asn input)
submission.val          validator messages; submission.dr: discrepancy report
submission.gbf          GenBank flat file preview (check it before submitting)

Submit: https://submit.ncbi.nlm.nih.gov/ -> GenBank -> "Upload a .sqn file" (or e-mail the .sqn to
gb-sub@ncbi.nlm.nih.gov). Fix every Error/Reject first; warnings may be explained in the comment box.
"""


# ------------------------------------------------------------------ UI ---- #
SUB_FIELDS = [("contact_first", "Contact first name"), ("contact_last", "Contact last name"),
              ("email", "Contact e-mail"), ("institution", "Institution"), ("department", "Department"),
              ("street", "Street"), ("city", "City"), ("state", "State/province"),
              ("postal_code", "Postal code"), ("country", "Country")]


def render(job_dir: Path, key: str) -> None:
    cfg = json.loads((job_dir / "job.json").read_text())
    params = cfg.get("params", {})
    gcode, circular = int(params.get("gcode", 2)), bool(params.get("circular", True))
    ids = [p.name for p in sorted((job_dir / "results").iterdir())
           if (p / f"{p.name}.tbl").exists()] if (job_dir / "results").exists() else []
    if not ids:
        st.info("No annotated sequences in this job.")
        return
    wd = job_dir / "submission"
    saved = json.loads((wd / "submitter.json").read_text()) if (wd / "submitter.json").exists() else {}
    sub = st.session_state.setdefault("sub_submitter", {})
    for k, v in saved.items():
        sub.setdefault(k, v)

    st.markdown("**1. Submitter and reference** (kept for your next submissions: download/upload the JSON)")
    up = st.file_uploader("Load submitter.json", type=["json"], key=f"{key}_subjson")
    if up is not None:
        try:
            sub.update(json.loads(up.getvalue()))
        except Exception:
            st.error("Invalid JSON.")
    cols = st.columns(5)
    for n, (k, lab) in enumerate(SUB_FIELDS):
        sub[k] = cols[n % 5].text_input(lab, sub.get(k, ""), key=f"{key}_{k}")
    sub["authors"] = st.text_area("Authors (one per line or ';'-separated: 'Last, First Middle')",
                                  sub.get("authors", ""), key=f"{key}_authors", height=80)
    sub["title"] = st.text_input("Reference title (manuscript, 'unpublished')",
                                 sub.get("title", "Complete mitochondrial genome of ..."), key=f"{key}_title")
    st.download_button("⬇ submitter.json", json.dumps(sub, indent=1), "submitter.json", "application/json",
                       key=f"{key}_subdl", on_click="ignore")

    st.markdown("**2. Source modifiers** (one row per sequence; edit in place or paste from a spreadsheet)")
    prev = wd / "source_modifiers.tsv"
    if prev.exists():
        df0 = pd.read_csv(prev, sep="\t", dtype=str).fillna("")
        df0 = df0[df0.ID.isin(ids)]
        df0 = pd.concat([df0, pd.DataFrame({"ID": [i for i in ids if i not in set(df0.ID)]})]).fillna("")
    else:
        df0 = pd.DataFrame({"ID": ids, "organism": params.get("organism", "")})
    for c in MODIFIERS:
        if c not in df0:
            df0[c] = ""
    df = st.data_editor(df0[["ID"] + MODIFIERS], hide_index=True, use_container_width=True,
                        disabled=["ID"], key=f"{key}_src")
    st.caption(f"Added automatically: location=mitochondrion, mgcode={gcode}, moltype=genomic DNA, "
               f"topology={'circular' if circular else 'linear'}.")

    problems = check_sources(df)
    missing = [lab for k, lab in SUB_FIELDS if not str(sub.get(k, "")).strip()]
    if not parse_authors(sub.get("authors", "")):
        missing.append("Authors")
    for m in problems:
        st.warning(m)
    if missing:
        st.info("Submitter fields still empty: " + ", ".join(missing))
    lookup = st.checkbox("Check organism names against NCBI Taxonomy (online)", True, key=f"{key}_tax")
    blocking = [m for m in problems if "organism is required" in m]
    if st.button("📤 Build submission (table2asn)", type="primary", key=f"{key}_go", disabled=bool(blocking),
                 help="Fill the organism of every sequence first." if blocking else None):
        with st.spinner("Running table2asn…"):
            st.session_state[f"{key}_res"] = build(job_dir, df, sub, gcode, circular, lookup)
    res = st.session_state.get(f"{key}_res")
    if not res:
        return
    if res.get("error"):
        st.error(res["error"])
        return
    msgs, dr = res["messages"], res["discrepancies"]
    bad = msgs[msgs.severity.isin(["Error", "Reject", "Fatal"])] if len(msgs) else msgs
    fatal = dr[dr.fatal] if len(dr) else dr
    if res["sqn"] is None:
        st.code(res.get("log", ""))
    if res["sqn"] is not None and not len(bad) and not len(fatal):
        st.success("✅ The .sqn passed validation with no errors. Review the warnings and the .gbf preview, "
                   "then submit it at submit.ncbi.nlm.nih.gov (GenBank → upload .sqn).")
    else:
        st.error(f"{len(bad)} error(s) and {len(fatal)} fatal discrepancy(ies) to fix before submitting.")
    st.download_button("⬇ Submission package (.zip: .sqn, .sbt, .fsa, .tbl, .val, .dr, .gbf)",
                       package(res["dir"]), export.job_file_name(job_dir, "genbank_submission.zip"), "application/zip",
                       key=f"{key}_zip", on_click="ignore")
    if not len(msgs):
        st.markdown("**Validator messages**: none.")
    else:
        st.markdown("**Validator messages**")
        order = {"Fatal": 0, "Reject": 1, "Error": 2, "Warning": 3, "Info": 4}
        st.dataframe(msgs.sort_values("severity", key=lambda s: s.map(order)), hide_index=True,
                     use_container_width=True)
    if len(dr):
        st.markdown("**Discrepancy report**")
        st.dataframe(dr, hide_index=True, use_container_width=True)
    gbf = res["dir"] / "submission.gbf"
    if gbf.exists():
        with st.expander("GenBank flat file preview (.gbf)"):
            st.code(gbf.read_text()[:60000], language="text")
