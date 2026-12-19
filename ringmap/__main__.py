"""CLI:
  python -m ringmap annotate genome.fa -o out/ --db data/db/refseq89m --gcode 5 [--anchor trnF]
  python -m ringmap benchmark curated.gbk --db data/db/refseq89m [--workers 4]
  python -m ringmap build-db mitochondrion.*.genomic.gbff.gz -o data/db/refseq_current --cm-from data/db/refseq89m
  python -m ringmap tools
  python -m ringmap run-job data/jobs/<id>     (used by the interface)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import genes, maps, refdb, tools
from .pipeline import Params


def _params(a) -> Params:
    return Params(db=a.db, gcode=a.gcode, threads=a.threads, circular=not a.linear,
                  anchor="" if a.anchor.lower() == "none" else a.anchor, anchor_revcomp=a.anchor_revcomp,
                  organism=a.organism, taxon=a.taxon, n_refs=a.n_refs, min_trna_votes=a.min_trna_votes,
                  splice=a.splice)


def _common(p):
    dbs = refdb.list_dbs()
    p.add_argument("--db", default=str(dbs[0]) if dbs else "", help="reference DB directory (MITOS layout)")
    p.add_argument("--gcode", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--linear", action="store_true", help="partial/linear genome")
    p.add_argument("--anchor", default="trnF", help=f"gene placed at position 1 (default trnF; 'none' = do not rotate). "
                                                    f"Options: {', '.join(genes.ALL_GENES)}")
    p.add_argument("--anchor-revcomp", action="store_true", help="reverse-complement if the anchor is on the - strand")
    p.add_argument("--organism", default="Unknown sp.")
    p.add_argument("--taxon", default="", help="lineage filter for the references (DB built with build-db)")
    p.add_argument("--n-refs", type=int, default=40)
    p.add_argument("--min-trna-votes", type=int, default=2)
    p.add_argument("--splice", action="store_true", help="allow introns (fungi/plants)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ringmap")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("annotate")
    pa.add_argument("fasta")
    pa.add_argument("-o", "--out", default="ringmap_out")
    pa.add_argument("--no-cache", action="store_true")
    pa.add_argument("--map-style", default=maps.STANDARD, choices=list(maps.LABELS), help="circular map (PNG and SVG)")
    _common(pa)

    pb = sub.add_parser("benchmark")
    pb.add_argument("gbk", nargs="+")
    pb.add_argument("-o", "--out", default="benchmark")
    pb.add_argument("--use-cache", action="store_true")
    pb.add_argument("--workers", type=int, default=1, help="genomes annotated in parallel")
    pb.add_argument("--no-leave-one-out", action="store_true",
                    help="keep the record itself among the references (optimistic)")
    _common(pb)

    pd_ = sub.add_parser("build-db")
    pd_.add_argument("gbff", nargs="+")
    pd_.add_argument("-o", "--out", required=True)
    pd_.add_argument("--cm-from", help="MITOS DB to copy the CMs from (ncRNA/)")
    pd_.add_argument("--taxon", help="keep only this lineage (e.g. Arthropoda)")
    pd_.add_argument("--all-status", action="store_true", help="include PROVISIONAL records (default: REVIEWED only)")
    pd_.add_argument("--keep-tool-annotated", action="store_true",
                     help="keep records annotated with MITOS/MitoZ (default: dropped)")

    ps = sub.add_parser("stop-table", help="add featureProt/stops.tsv (curated start codons and "
                        "complete/partial stops) to a DB built before v0.3.0, from the same .gbff")
    ps.add_argument("gbff", nargs="+")
    ps.add_argument("--db", required=True)

    pr = sub.add_parser("run-job")
    pr.add_argument("job_dir")
    sub.add_parser("tools")

    a = ap.parse_args(argv)
    if a.cmd == "tools":
        for k, v in tools.available().items():
            print(f"{k:12} {v or '-- not found --'}")
        print("DBs:", ", ".join(map(str, refdb.list_dbs())) or "-- none --")
    elif a.cmd == "run-job":
        from .jobs import run_job
        run_job(a.job_dir)
    elif a.cmd == "build-db":
        counts = refdb.build_from_refseq(a.gbff, a.out, a.cm_from, a.taxon,
                                         not a.all_status, not a.keep_tool_annotated)
        print("\n".join(f"{g}\t{n}" for g, n in sorted(counts.items())))
    elif a.cmd == "stop-table":
        print(f"{refdb.write_stop_table(a.gbff, a.db)} CDS written to {a.db}/featureProt/stops.tsv")
        print(f"{refdb.write_gene_order(a.gbff, a.db)} gene orders written to {a.db}/featureProt/gene_order.tsv")
    elif a.cmd == "annotate":
        from .jobs import parse_fasta, write_outputs
        from .cache import cached_annotate
        recs, warns = parse_fasta(Path(a.fasta).read_text())
        for w in warns:
            print("WARNING:", w, file=sys.stderr)
        p = _params(a)
        for uid, _, seq in recs:
            ann, cached = cached_annotate(uid, seq, p, not a.no_cache)
            write_outputs(ann, Path(a.out) / uid, a.map_style)
            q = ann.qc
            print(f"{uid}\t{q['PCGs']} PCG\t{q['rRNAs']} rRNA\t{q['tRNAs']} tRNA\tmissing: {q['missing']}"
                  f"\t{ann.timings.get('total', '-')}s{' (cache)' if cached else ''}")
            for i in q["issues"]:
                print(f"   - {i}")
    elif a.cmd == "benchmark":
        from . import benchmark
        detail, summary = benchmark.run(a.gbk, _params(a), a.use_cache,
                                        log=lambda m: print(m, file=sys.stderr),
                                        leave_one_out=not a.no_leave_one_out, workers=a.workers)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        detail.to_csv(out / "per_gene.tsv", sep="\t", index=False)
        summary.to_csv(out / "summary.tsv", sep="\t", index=False)
        print(summary.to_string(index=False))
        print(f"mean time per genome: {summary.attrs.get('seconds_per_genome')} s")
        bad = detail[(detail.status != "TP") | (detail.d5.abs() > 0) | (detail.d3.abs() > 0)]
        if len(bad):
            print("\nDiscrepancies:\n" + bad.to_string(index=False))


if __name__ == "__main__":
    main()
