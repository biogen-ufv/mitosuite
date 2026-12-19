"""Species delimitation (ASAP, ABGD, mPTP) on a known answer: COX1 of 6 species (5 birds and human),
4 simulated individuals each (~0.5% differences). Needs the image's asap/abgd/mptp/FastTree."""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Bio import SeqIO

from common import delimit as D

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, got, exp):
    ok = got == exp
    print(("OK  " if ok else "FAIL"), name, got, "" if ok else f"(expected {exp})")
    if not ok:
        fails.append(name)


# SPART parsing and helpers (no programs needed)
check("equal length without gaps is not an alignment", D.is_aligned({"a": "ACGT", "b": "ACGA"}), False)
check("gapped equal length is an alignment", D.is_aligned({"a": "AC-T", "b": "ACGA"}), True)
part = {"a": "G1", "b": "G1", "c": "G2"}
check("match ratio", D.match_labels(part, {"a": "x", "b": "x", "c": "y"}), 1.0)
check("match ratio, identical partitions", D.match_ratio(part, {"a": 9, "b": 9, "c": 8}), 1.0)
check("match ratio, 1 of 2+3 groups shared", round(D.match_ratio(part, {"a": 1, "b": 2, "c": 3}), 3), 0.4)
import pandas as pd
dd = pd.DataFrame([[0, .01, .05], [.01, 0, .04], [.05, .04, 0]], index=list("abc"), columns=list("abc"))
check("threshold 2%: a+b, c", sorted(map(sorted, D._groups(D.threshold_otus(dd, 0.02)))), [["a", "b"], ["c"]])
check("threshold 4% chains c to b", len(set(D.threshold_otus(dd, 0.04).values())), 1)
sp = D.to_spart({"m1": part, "m2": {"a": "x", "b": "y", "c": "y"}})
import tempfile as _t, os as _o
_f = _o.path.join(_t.mkdtemp(), "x.spart"); open(_f, "w").write(sp)
back = D.parse_spart(_f)
check("SPART round trip", (back["names"], back["counts"], back["assign"]), (["m1", "m2"], [2, 2],
      {"a": [1, 1], "b": [1, 2], "c": [2, 2]}))
check("majority partition", len(set(D.majority_partition({"m1": part, "m2": part, "m3": {"a": 1, "b": 2, "c": 3}}).values())), 2)

# GenBank organism feature naming, underscore removal, italics & iTOL export (no external programs needed)
from Bio.Seq import Seq
from Bio.SeqFeature import FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord
import app_delimit as AD
from common import delimit_itol as ITOL, delimit_plots as P
from common.rflp import gbk_organism, records_from_genbank

_r_src = SeqRecord(
    Seq("ATGCGTACG"), id="CONTIG_001", annotations={"organism": "Wrong header sp."},
    features=[
        SeqFeature(FeatureLocation(0, 9, 1), type="source", qualifiers={"organism": ["Plestiodon_laticeps"]}),
        SeqFeature(FeatureLocation(0, 9, 1), type="CDS", qualifiers={"gene": ["COX1"]}),
    ],
)
_r_dup = SeqRecord(
    Seq("ATGCGTACA"), id="NC_999999.1", annotations={"organism": "."},
    features=[
        SeqFeature(FeatureLocation(0, 9, 1), type="source", qualifiers={"organism": ["Plestiodon  laticeps"]}),
        SeqFeature(FeatureLocation(0, 9, 1), type="CDS", qualifiers={"gene": ["COX1"]}),
    ],
)
_r_hdr = SeqRecord(
    Seq("ATGCGTACC"), id="NC_888888.1", annotations={"organism": "Accipiter_nisus"},
    features=[
        SeqFeature(FeatureLocation(0, 9, 1), type="source", qualifiers={}),
        SeqFeature(FeatureLocation(0, 9, 1), type="CDS", qualifiers={"gene": ["COX1"]}),
    ],
)
_r_none = SeqRecord(
    Seq("ATGCGTACT"), id="FALLBACK_ID", annotations={"organism": "."},
    features=[SeqFeature(FeatureLocation(0, 9, 1), type="CDS", qualifiers={"gene": ["COX1"]})],
)
check("gbk_organism prefers source /organism and removes underscores", gbk_organism(_r_src), "Plestiodon laticeps")
check("gbk_organism normalizes whitespace", gbk_organism(_r_dup), "Plestiodon laticeps")
check("gbk_organism falls back to header ORGANISM without underscores", gbk_organism(_r_hdr), "Accipiter nisus")
check("gbk_organism ignores dot placeholder", gbk_organism(_r_none), "")
check("records_from_genbank uses source /organism", [x[1] for x in records_from_genbank([_r_src, _r_none], "COX1")],
      ["Plestiodon laticeps", "FALLBACK_ID"])
_gseqs, _glabels = AD._build_inputs(AD._gbk_rows([_r_src, _r_dup, _r_hdr, _r_none], "COX1"))
check("delimit GBK sequence names use organism without underscores", list(_gseqs),
      ["Plestiodon laticeps", "Plestiodon laticeps 2", "Accipiter nisus", "FALLBACK ID"])
check("delimit GBK labels keep un-suffixed organism", _glabels,
      {"Plestiodon laticeps": "Plestiodon laticeps", "Plestiodon laticeps 2": "Plestiodon laticeps",
       "Accipiter nisus": "Accipiter nisus", "FALLBACK ID": "FALLBACK ID"})
check("display names do not duplicate organism", AD._display_names(list(_gseqs), _glabels),
      {k: k for k in _gseqs})
check("clean_species_label removes underscores but keeps RefSeq prefix",
      P.clean_species_label("NC_024682.1_Mionectes_oleagineus"), "NC_024682.1 Mionectes oleagineus")
check("format_tip_label rescues truncated 16-char LOCUS even when show_label=False",
      P.format_tip_label("Sarotherodon_mel", "Sarotherodon melanotheron heudelotii", show_label=False),
      "Sarotherodon melanotheron heudelotii")
_svg_in = '<svg width="200" height="50" viewBox="0 0 200 50"><text x="150" y="20" font-size="10">S0001</text></svg>'
_svg_out = P._rename_svg(_svg_in, {"S0001": "Sarotherodon_melanotheron_heudelotii"}, italic=True)
check("SVG rename removes underscores and italicizes",
      "Sarotherodon melanotheron heudelotii" in _svg_out and 'font-style="italic"' in _svg_out, True)
_aves = list(SeqIO.parse(os.path.join(HERE, "smoke/data/aves5.gb"), "genbank"))
_aseqs, _alabels = AD._build_inputs(AD._gbk_rows(_aves, "COX1"))
check("aves5.gb uses organism feature only", list(_aseqs),
      ["Mionectes oleagineus", "Eremophila alpestris", "Accipiter nisus",
       "Picumnus innominatus", "Phalcoboenus australis"])

# Summary figure italics & iTOL bundle export (synthetic tree, no external programs needed)
_tmp_itol = tempfile.mkdtemp()
_tree_path = os.path.join(_tmp_itol, "rooted.nwk")
open(_tree_path, "w").write("((S0001:0.01,S0002:0.01):0.05,(S0003:0.02,S0004:0.02):0.04);")
_idmap = {"S0001": "Sarotherodon melanotheron heudelotii", "S0002": "Sarotherodon melanotheron heudelotii 2",
          "S0003": "Coptodon guineensis", "S0004": "Coptodon rendalli"}
_ilabels = {"Sarotherodon melanotheron heudelotii": "Sarotherodon melanotheron heudelotii",
            "Sarotherodon melanotheron heudelotii 2": "Sarotherodon melanotheron heudelotii",
            "Coptodon guineensis": "Coptodon guineensis", "Coptodon rendalli": "Coptodon rendalli"}
_iparts = {
    "ASAP": {v: ("G1" if "Sarotherodon" in v else "G2") for v in _idmap.values()},
    "mPTP": {v: ("G1" if "Sarotherodon" in v else ("G2" if "guineensis" in v else "G3")) for v in _idmap.values()},
    "Majority": {v: ("C1" if "Sarotherodon" in v else ("C2" if "guineensis" in v else "C3")) for v in _idmap.values()},
}
_idist = pd.DataFrame(
    [[0.0, 0.004, 0.08, 0.09], [0.004, 0.0, 0.081, 0.091], [0.08, 0.081, 0.0, 0.05], [0.09, 0.091, 0.05, 0.0]],
    index=list(_idmap.values()), columns=list(_idmap.values()),
)
_isup = pd.DataFrame([
    {"species": "G1", "n": 2, "P(not split)": 0.97, "P(not merged)": 1.0},
    {"species": "G2", "n": 1, "P(not split)": 1.0, "P(not merged)": 0.95},
    {"species": "G3", "n": 1, "P(not split)": 1.0, "P(not merged)": 0.95},
])
_ires = {"tree": _tree_path, "idmap": _idmap, "alignment": {v: "ACGT" for v in _idmap.values()},
         "parts": _iparts, "dist": _idist, "mPTP": {"support": _isup}}
_sfig = P.summary_figure(_tree_path, _iparts, _idmap, labels=_ilabels, italic=True)
check("summary_figure renders italic species labels",
      all(t.get_fontstyle() == "italic" and "_" not in t.get_text() for t in _sfig.axes[1].texts), True)
_ibundle = ITOL.build_itol_bundle(_ires, labels=_ilabels, italic=True)
check("iTOL bundle has tree, labels, style, strips, gap, support, popups & README",
      all(any(f.endswith(suf) for f in _ibundle) for suf in
          ("tree.nwk", "01_labels.txt", "02_label_style_italic.txt", "_strip_ASAP.txt",
           "_strip_mPTP.txt", "_barcode_gap_k2p.txt", "_mptp_support.txt", "_popup_details.txt",
           "summary_table.tsv", "README_iTOL.txt")), True)
check("iTOL labels remove underscores",
      "Sarotherodon_melanotheron_heudelotii\tSarotherodon melanotheron heudelotii" in _ibundle["01_labels.txt"], True)
check("iTOL style sets italic", "\tlabel\tnode\t#111827\t1\titalic" in _ibundle["02_label_style_italic.txt"], True)
_sup_file = next(k for k in _ibundle if k.endswith("_mptp_support.txt"))
check("iTOL mPTP support uses MRCA leafA|leafB syntax",
      "Sarotherodon_melanotheron_heudelotii|Sarotherodon_melanotheron_heudelotii_2\t0.97" in _ibundle[_sup_file]
      or "Sarotherodon_melanotheron_heudelotii_2|Sarotherodon_melanotheron_heudelotii\t0.97" in _ibundle[_sup_file], True)
_pop_file = next(k for k in _ibundle if k.endswith("_popup_details.txt"))
check("iTOL popup includes italic species and barcode gap",
      "<i>Sarotherodon melanotheron heudelotii</i>" in _ibundle[_pop_file] and "Barcode gap:" in _ibundle[_pop_file], True)
_izip = ITOL.build_itol_zip(_ires, labels=_ilabels)
check("iTOL zip archive is valid", _izip[:2] == b"PK" and len(_izip) > 500, True)

# PhyloStudio direct handoff payload (tree + delimitation CSV + clean species renames)
_ps = ITOL.build_phylostudio_payload(_ires, labels=_ilabels)
check("PhyloStudio payload has tree_text, dataset_csv and renames",
      bool(_ps.get("tree_text")) and bool(_ps.get("dataset_csv")) and bool(_ps.get("renames")), True)
check("PhyloStudio renames remove underscores",
      _ps["renames"].get("Sarotherodon_melanotheron_heudelotii"), "Sarotherodon melanotheron heudelotii")
check("PhyloStudio dataset_csv has Taxon, methods and barcode gap",
      all(h in _ps["dataset_csv"].splitlines()[0] for h in
          ("Taxon", "ASAP", "mPTP", "Majority", "Max_intraspecific_K2P_pct", "Barcode_gap_pct")), True)

# ABGD automatic lower-X retry and clean error message (mocked subprocess)
from unittest import mock as _mock
_abgd_calls = []
def _fake_abgd_retry(cmd, **kw):
    x_idx = cmd.index("-X") + 1
    x_val = float(cmd[x_idx])
    out_dir = cmd[cmd.index("-o") + 1]
    _abgd_calls.append(x_val)
    if x_val >= 1.0:
        return _mock.Mock(returncode=0, stderr="", stdout=(
            "Partition 1 : found 1 group (prior maximal distance P= 0.001000) Stop here "
            "Only one partition found with your data. Nothing to output. "
            "You should try to rerun with a lower X (< 1.500000) Stop here<BR>"
        ))
    sp_txt = D.to_spart({"P1": {"S0001": "G1", "S0002": "G1", "S0003": "G2"}})
    open(os.path.join(out_dir, "aln.spart"), "w").write(sp_txt)
    return _mock.Mock(returncode=0, stderr="", stdout="Partition 1 : 2 / 2 groups with / out recursion for P= 0.001000\n")

with _mock.patch.object(D.subprocess, "run", side_effect=_fake_abgd_retry):
    _abgd_res = D.run_abgd("aln.fasta", tempfile.mkdtemp(), slope=1.5,
                           idmap={"S0001": "Sp A", "S0002": "Sp A 2", "S0003": "Sp B"})
check("ABGD auto-retries lower X until partitions found", (_abgd_calls, _abgd_res["slope_used"]), ([1.5, 1.0, 0.8], 0.8))
check("ABGD notes lowered X in chosen summary", "automatically lowered from 1.5 to 0.8" in _abgd_res["chosen"], True)

def _fake_abgd_fail(cmd, **kw):
    return _mock.Mock(returncode=0, stderr="", stdout=(
        "Only one partition found with your data. Nothing to output. "
        "You should try to rerun with a lower X (< 1.500000) Stop here<BR>"
    ))

_abgd_err = ""
with _mock.patch.object(D.subprocess, "run", side_effect=_fake_abgd_fail):
    try:
        D.run_abgd("aln.fasta", tempfile.mkdtemp(), slope=1.5)
    except RuntimeError as _exc:
        _abgd_err = str(_exc)
check("ABGD clean error without HTML tags when all X fail",
      "found no barcode gap" in _abgd_err and "<BR>" not in _abgd_err, True)

if not all(D.tools().get(t) for t in ("asap", "abgd", "mptp")):
    print("delimitation programs not installed: skipped")
else:
    seqs = {r.id: str(r.seq) for r in SeqIO.parse(os.path.join(HERE, "smoke/data/delimit_cox1.fasta"), "fasta")}
    labels = {k: k.rsplit("_", 1)[0] for k in seqs}
    res = D.run_all(seqs, ["ASAP", "ABGD", "mPTP", "PTP", "Threshold"], workdir=tempfile.mkdtemp(), mcmc=200000)
    check("no method failed", res["errors"], {})
    for m in ("ABGD", "mPTP", "PTP", "Threshold"):
        check(f"{m} recovers the 6 species", D.match_labels(res["parts"][m], labels), 1.0)
    asap6 = [k for k, p in res["ASAP"]["partitions"].items() if D.match_labels(p, labels) == 1.0]
    check("ASAP: the 6-species partition among the 3 best", bool(asap6), True)
    a, b = "Homo_sapiens_1", "Homo_sapiens_2"
    check("two humans: same species (ABGD, mPTP)", [res["parts"][m][a] == res["parts"][m][b] for m in ("ABGD", "mPTP")],
          [True, True])
    a, b = "Accipiter_nisus_1", "Picumnus_innominatus_1"
    check("hawk vs woodpecker: different (all)", [res["parts"][m][a] == res["parts"][m][b] for m in res["parts"]],
          [False] * len(res["parts"]))
    post = res["mPTP"]["posterior"]
    check("MCMC posterior sums to 1", round(post["posterior"].sum(), 2), 1.0)
    check("MCMC support for the 6 ML species", len(res["mPTP"]["support"]), 6)
    check("support values are probabilities", bool(res["mPTP"]["support"][["P(not split)", "P(not merged)"]]
                                                   .stack().between(0, 1).all()), True)
    from common import delimit_plots as P
    check("tree for the summary figure", bool(res.get("tree")), True)
    fig = P.summary_figure(res["tree"], res["parts"], res["idmap"], labels)
    check("summary figure: one bar column per method", len(fig.axes[2].patches) >= 6 * len(res["parts"]) - 1, True)
    order = P.leaf_order(res["tree"], res["idmap"])
    check("leaf order covers every sequence", sorted(order), sorted(seqs))
    svgs = P.program_svgs(res["work"], res["idmap"])
    check("program graphics of ASAP, ABGD and mPTP", {m for m, *_ in svgs} >= {"ASAP", "ABGD", "mPTP"}, True)
    check("no S0001-style IDs left in the graphics", any(re.search(r"\bS\d{4}\b", x) for *_, x in svgs), False)
    png = P.svg_to_png(svgs[0][2])
    check("SVG -> high-resolution PNG", png is not None and png[:4] == b"\x89PNG", True)
    gap = D.barcode_gap(res["dist"], labels)
    check("barcode gap for every sequence", int((gap["barcode gap"] > 0).sum()), len(gap))
print("\n", "ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")


def test_all_checks_pass():
    """pytest entry point: the checks above ran at import."""
    assert not fails, fails


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
