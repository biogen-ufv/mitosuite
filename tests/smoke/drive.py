"""Drives MitoSuite in headless Chromium: per module, uploads real data, clicks the run buttons,
visits the tabs, then reports Streamlit exceptions, broken images, console errors and validates
every SVG/PNG download. Usage: python drive.py [module ...]"""
import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

import os

BASE = os.environ.get("MITOSUITE_URL", "http://app:8501/mitosuite/")
PROBLEMS = []
D = "/data"
OUT = Path("/out")
OUT.mkdir(exist_ok=True)

R = {
    "viewer": ("Circular Genome Viewer", [("upload", 0, ["NC_024682.1.gb", "NC_025580.1.gb", "NC_048470.1.gb"]),
                                          ("click", "Generate Genomic Map")]),
    "order": ("Gene Order Analysis", [("upload", 0, ["aves5.gb"])]),
    "spacer": ("Spacers and Overlaps", [("upload", 0, ["homo_sapiens-mitNC_012920.gb"]), ("click", "Run Extraction"),
                              ("click", "Run Cross-BLAST")]),
    "rrna": ("rRNA Structural", [("upload", 0, ["aves5.gb"]), ("click", "Extract 12S and 16S"), ("click", "Fold Secondary"),
                      ("tabclick", ["Evaluate Functional Integrity"])]),
    "trna": ("tRNA Structural", [("upload", 0, ["homo_sapiens-mitNC_012920.gb"]), ("click", "Process & Generate 2D")]),
    "repeats": ("Repeats Analysis", [("upload", 0, ["homo_sapiens-mitNC_012920.fasta"]), ("click", "Run Analysis")]),
    "qmgr": ("qMGR", [("upload", 0, ["aves5.gb"]), ("tabs",)]),
    "qgo": ("qGO", [("upload", 0, ["aves5.gb"]), ("tabs",)]),
    "crexlike": ("CREx", [("upload", 0, ["aves5.gb"]), ("tabs",)]),
    "protein": ("Protein Extraction", [("upload", 0, ["aves5.gb"]), ("click", "Extract DNA & Proteins"), ("tabclick",
                ["Run Physicochemical Analysis", "Generate Comparative Hydropathy Plot", "Calculate Identity Matrix"])]),
    "mauve": ("Mauve", [("upload", 0, ["NC_024682.1.fasta", "NC_025580.1.fasta", "NC_048470.1.fasta"]),
                        ("click", "Run Direct"), ("tabs",)]),
    "basicstats": ("Basic Stats", [("upload", 0, ["aves5.gb"]), ("click", "Run Extraction"), ("tabs",)]),
    "snp": ("MitoSNP", []),
    "diversity": ("Nucleotide Diversity", [("upload", 0, ["aves5.gb"]), ("click", "Run (")]),
    "about": ("About & Citation", []),
    "orgfix": ("Organism Name Fixer", [("upload", 0, ["unknown_sp.gbk"])]),
    "hclean": ("FASTA Header Normalizer", [("upload", 0, ["unknown_sp.fasta"]), ("click", "Process FASTA Headers")]),
    "report": ("Mitogenome Report", [("upload", 0, ["aves5.gb"]), ("click", "Generate report")]),
    "haplo": ("MitoHaplo", [("radio", "Example data"), ("tabs",)]),
    "haplo_gb": ("MitoHaplo", [("upload", 0, ["aves5.gb"]), ("tabs",)]),
    "rflp": ("MitoRFLP", [("upload", 0, ["aves5.gb"]), ("click", "Find markers"), ("tabs",)]),
    "delimit": ("Species Delimitation", [("upload", 0, ["delimit_cox1.fasta"]), ("click", "Delimit species"),
                                         ("tabs",)]),
    "smithhunter": ("SmithHunter", [("upload", 0, ["smith_NC_000857.1.gb"]),
                                    ("upload", 1, ["smith_lib1.fastq.gz", "smith_lib2.fastq.gz", "smith_lib3.fastq.gz"]),
                                    ("upload", 2, ["smith_utrs.fasta"]), ("click", "Submit"),
                                    ("wait", "smithRNAs", 600), ("tabs",)]),
    "trf": ("TRF", [("upload", 0, ["trf_synthetic.fasta"]), ("click", "Run TRF")]),
    "repbase": ("RepBase", [("upload", 0, ["repbase_alu_fragment.fasta"]), ("click", "Run BLAST Search")]),
    "dfam": ("Dfam Search", [("upload", 0, ["homo_sapiens-mitNC_012920.fasta"]), ("click", "Run Direct")]),
}


def idle(page, timeout=600):
    """Waits until Streamlit stops running (status widget gone) and the DOM is stable."""
    t0 = time.time()
    page.wait_for_timeout(1200)
    while time.time() - t0 < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        if not running:
            page.wait_for_timeout(800)
            if not page.locator('[data-testid="stStatusWidget"]').count():
                return True
        page.wait_for_timeout(1000)
    return False


def _text_kind(data):
    """'text' for UTF-8 tables/sequences (CSV, FASTA, NEXUS, Newick, GraphML), else 'other'."""
    try:
        t = data[:20000].decode("utf-8")
    except UnicodeDecodeError:
        return "other"
    return "text" if t.strip() and sum(c.isprintable() or c in "\r\n\t" for c in t) / len(t) > 0.99 else "other"


def check_downloads(page, key, log):
    res = []
    btns = page.locator('[data-testid="stDownloadButton"] button')
    for i in range(btns.count()):
        b = btns.nth(i)
        try:
            if not b.is_visible():
                continue
            label = b.inner_text(timeout=3000).strip()
        except Exception:
            continue
        if not re.search(r"svg|png|figure|plot|image|map|diagram|structure", label, re.I):
            continue
        try:
            with page.expect_download(timeout=60000) as dl:
                b.click()
            d = dl.value
            p = OUT / f"{key}_{i}_{d.suggested_filename}"
            d.save_as(p)
            data = p.read_bytes()
            kind = ("png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "svg" if b"<svg" in data[:5000]
                    else "zip" if data[:2] == b"PK" else "pdf" if data[:4] == b"%PDF" else _text_kind(data))
            # small tables are fine when they have a header and data rows
            ok = (len(data) > 200 or (kind == "text" and data.count(b"\n") >= 2)) and (kind != "other")
            info = f"{label[:50]!r} -> {d.suggested_filename} {len(data)} B {kind}"
            if kind == "svg":
                txt = data.decode("utf-8", "replace")
                m = re.search(r"<svg[^>]*>", txt)
                tag = m.group(0)[:200] if m else ""
                info += f" tag={tag}"
                if 'width="100%"' in tag or "viewBox" not in tag and "width" not in tag:
                    info += "  [SEM TAMANHO INTRÍNSECO]"
            res.append(("OK " if ok else "BAD ") + info)
        except Exception as e:
            res.append(f"FAIL {label[:50]!r}: {str(e)[:120]}")
    return res


def state(page, key, step, log):
    exc = [e.inner_text()[:300] for e in page.locator('[data-testid="stException"]').all()]
    err = [e.inner_text()[:200] for e in page.locator('[data-testid="stAlertContentError"]').all()]
    warn = [e.inner_text()[:150] for e in page.locator('[data-testid="stAlertContentWarning"]').all()]
    imgs = page.evaluate("""() => [...document.images].map(i => ({src: i.src.slice(0, 60), ok: i.complete && i.naturalWidth > 0,
        w: i.naturalWidth, h: i.naturalHeight, cw: i.clientWidth, ch: i.clientHeight}))""")
    frames = page.locator("iframe").count()
    svgs = page.locator("svg.main-svg, .stPlotlyChart").count()
    broken = [i for i in imgs if not i["ok"] or (i["cw"] == 0 and i["w"] > 50)]
    tiny = [i for i in imgs if i["ok"] and i["w"] > 50 and 0 < i["ch"] < 40]
    log.append(f"  [{step}] exceptions={len(exc)} errors={len(err)} warnings={len(warn)} imgs={len(imgs)} "
               f"broken={len(broken)} tiny={len(tiny)} plotly={svgs} iframes={frames}")
    if "[object " in page.locator('[data-testid="stMain"]').inner_text():
        log.append("    ERR an element was drawn as text ([object ...])")
    for x in exc:
        log.append("    EXC " + x.replace("\n", " | "))
    for x in err:
        log.append("    ERR " + x.replace("\n", " | "))
    for x in warn[:3]:
        log.append("    WARN " + x.replace("\n", " | "))
    for x in broken[:5] + tiny[:5]:
        log.append(f"    IMG {x}")


HUB_TITLES = ["Composition & Evolution", "Gene Order & Rearrangements", "tRNA & rRNA Structures",
              "Repeats & Mobile Elements", "Variants & Haplogroups"]


def goto_module(page, title):
    """Sidebar button, or hub button + the module in the hub selector."""
    page.locator('[data-panel="modules"]').click()         # the sidebar may be on Workspace or Options
    sb = page.locator('[data-testid="stSidebar"] button', has_text=title)
    if sb.count():
        sb.first.click()
        idle(page)
        return
    for h in HUB_TITLES:
        page.locator('[data-testid="stSidebar"] button', has_text=h).first.click()
        idle(page)
        opt = page.locator('[data-testid="stMain"] [data-testid="stButtonGroup"] button', has_text=title)
        if opt.count():
            opt.first.click()
            idle(page)
            return
    raise RuntimeError(f"module {title!r} not found")


def run(key, title, steps):
    log = [f"== {key}"]
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 6000}, accept_downloads=True)
        console = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text[:200]}") if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append(f"pageerror: {str(e)[:200]}"))
        page.goto(BASE, wait_until="networkidle")
        idle(page)
        if WS:
            sb = page.locator('[data-testid="stSidebar"]')
            sb.get_by_text("Workspace ·").first.click()
            page.wait_for_timeout(800)
            sb.locator('input[type="file"]').first.set_input_files([f"{D}/{f}" for f in WS])
            idle(page)
            sb.locator("button", has_text="Add to workspace").first.click()
            idle(page)
            log.append("  workspace: " + sb.get_by_text("Workspace ·").first.inner_text())
        goto_module(page, title)
        if WS:
            steps = [s for s in steps if s[0] != "upload"]
            n = page.get_by_text("📁 Workspace (").count()
            log.append(f"  workspace radio present: {n}")
        for st in steps:
            try:
                if st[0] == "upload":
                    inp = page.locator('[data-testid="stMain"] input[type="file"]').nth(st[1])
                    inp.set_input_files([f"{D}/{f}" for f in st[2]])
                    idle(page)
                elif st[0] == "radio":
                    page.locator('[data-testid="stMain"] label', has_text=st[1]).first.click()
                    idle(page)
                elif st[0] == "wait":                     # background job: wait for a result text
                    page.locator('[data-testid="stMetricLabel"]', has_text=st[1]).first.wait_for(
                        timeout=st[2] * 1000)
                    idle(page)
                elif st[0] == "click":
                    btn = page.locator("button:visible", has_text=st[1]).first
                    btn.wait_for(timeout=20000)
                    btn.click()
                    idle(page)
                elif st[0] == "tabs":
                    tabs = page.locator('[role="tab"]')
                    # nested tabs: visit the inner ones of the open tab first (in reverse, so the
                    # outer tabs, which hide them, come last); skip tabs hidden by an outer one
                    for i in reversed(range(tabs.count())):
                        if not tabs.nth(i).is_visible():
                            continue
                        tabs.nth(i).click()
                        idle(page)
                        state(page, key, f"tab {tabs.nth(i).inner_text()[:30]}", log)
                        page.screenshot(path=str(OUT / f"{key}_tab{i}.png"), full_page=True)
                        log += ["    " + x for x in check_downloads(page, f"{key}_tab{i}", log)]
                    continue
                elif st[0] == "tabclick":
                    tabs = page.locator('[role="tab"]')
                    for i in range(tabs.count()):
                        tabs.nth(i).click()
                        idle(page)
                        for txt in st[1]:
                            bt = page.locator("button:visible", has_text=txt)
                            if bt.count():
                                bt.first.click()
                                idle(page)
                        state(page, key, f"tab {tabs.nth(i).inner_text()[:30]}", log)
                        page.screenshot(path=str(OUT / f"{key}_tab{i}.png"), full_page=True)
                        log += ["    " + x for x in check_downloads(page, f"{key}_tab{i}", log)]
                    continue
                state(page, key, " ".join(map(str, st[:2]))[:40], log)
            except Exception as e:
                log.append(f"  STEP FAIL {st[:2]}: {str(e)[:200]}")
        page.screenshot(path=str(OUT / f"{key}_final.png"), full_page=True)
        log += ["    " + x for x in check_downloads(page, key, log)]
        for c in console[:8]:
            log.append("    CONSOLE " + c)
        b.close()
    print("\n".join(log), flush=True)
    bad = [x for x in log if re.search(r"^\s+(EXC|ERR|FAIL|STEP FAIL|CONSOLE pageerror)", x)
           or re.search(r"exceptions=[1-9]", x)
           or (x.strip().startswith("BAD") and ".zip" not in x)]
    PROBLEMS.extend(f"{key}: {b.strip()[:160]}" for b in bad)


WS = []
if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].startswith("--ws="):
        WS = args.pop(0)[5:].split(",")
    keys = args or list(R)
    for k in keys:
        try:
            run(k, *R[k])
        except Exception as e:
            PROBLEMS.append(f"{k}: crashed: {str(e)[:160]}")
    print("\n=== SMOKE TEST:", "OK" if not PROBLEMS else f"{len(PROBLEMS)} problem(s)")
    for p in PROBLEMS:
        print("  -", p)
    sys.exit(1 if PROBLEMS else 0)
