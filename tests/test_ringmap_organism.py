import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ringmap.jobs import organism_from_header as f, parse_fasta
cases = {
 "NC_012920.1 Homo sapiens mitochondrion, complete genome": "Homo sapiens",
 "MN123456.1 Bos taurus indicus mitochondrion, complete genome": "Bos taurus indicus",
 "seq1 [organism=Danio rerio] [location=mitochondrion]": "Danio rerio",
 "Homo_sapiens_mt": "Homo sapiens",
 "KX1.1 Hoplias sp. MG01 mitochondrion, complete genome": "Hoplias sp. MG01",
 "AB1.1 Astyanax cf. lacustris isolate X1 mitochondrion": "Astyanax cf. lacustris",
 "OQ1.1 Mionectes oleagineus voucher LSUMZ 1 mitochondrion, complete genome": "Mionectes oleagineus",
 "contig_12 length=16500": None,
 "seq1": None,
 "PX1.1 Unverified: Rhamdia quelen mitochondrion, complete genome": "Rhamdia quelen",
}
bad = 0
for d, exp in cases.items():
    got = f(d)
    print(("OK  " if got == exp else "BAD ") + f"{d!r} -> {got!r}"); bad += got != exp
# run_job path: uid stripped from 'uid orig description'
recs,_ = parse_fasta(">NC_012920.1 Homo sapiens mitochondrion\nACGT\n")
uid, desc, _ = recs[0]; line = f"{uid} {desc}"
print("run_job:", f(line[len(uid):]))


def test_organism_from_header():
    """pytest entry point: the cases above ran at import."""
    assert bad == 0, f"{bad} header(s) parsed wrongly"


if __name__ == "__main__":
    sys.exit(bad)
