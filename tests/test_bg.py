"""common.bg: the worker side of the background runs (no Redis needed), and the functions it runs."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from common import bg


def double(x, workdir=None, progress=None):
    if progress:
        progress(0.5, "half")
    if workdir:
        Path(workdir, "seen.txt").write_text("ok")
    return {"x": x * 2, "workdir": workdir, "had_progress": progress is not None}


def no_progress(x):
    return x + 1


def boom():
    raise ValueError("bad input")


class TestWorkerRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(bg, "DATA", Path(self.tmp.name))
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_result_workdir_progress_and_mails(self):
        with mock.patch("common.notify.job_started") as st, mock.patch("common.notify.job_finished") as fi:
            path = bg.worker_run("tests.test_bg:double", {"x": 21, "workdir": bg.WORKDIR}, "Tool", "thing", "lbl",
                                 user_email="a@b.org", notification_job_id="j1")
        res = bg.load("j1")
        self.assertEqual(path, str(Path(self.tmp.name) / "j1" / "result.pkl"))
        self.assertEqual(res["x"], 42)
        self.assertTrue(res["had_progress"])
        self.assertEqual(Path(res["workdir"]), Path(self.tmp.name) / "j1" / "work")
        self.assertTrue((Path(res["workdir"]) / "seen.txt").exists())
        st.assert_called_once()
        fi.assert_called_once()
        self.assertEqual(fi.call_args.args[:5], ("a@b.org", "Tool", "thing", "j1", "lbl"))

    def test_function_without_progress_and_no_mail(self):
        with mock.patch("common.notify.job_started") as st:
            bg.worker_run("tests.test_bg:no_progress", {"x": 1}, "T", "w", "l", notification_job_id="j2")
        self.assertEqual(bg.load("j2"), 2)
        st.assert_not_called()

    def test_failure_raises_and_writes_no_result(self):
        with self.assertRaises(ValueError):
            bg.worker_run("tests.test_bg:boom", {}, "T", "w", "l", notification_job_id="j3")
        self.assertFalse((Path(self.tmp.name) / "j3" / "result.pkl").exists())

    def test_cleanup_keeps_recent(self):
        old, new = Path(self.tmp.name) / "old", Path(self.tmp.name) / "new"
        old.mkdir()
        new.mkdir()
        t = time.time() - (bg.RETENTION_DAYS + 1) * 86400
        os.utime(old, (t, t))
        self.assertEqual(bg.cleanup(), 1)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())

    def test_every_page_has_a_tool_and_a_result_key(self):
        from common import jobs
        for page in bg.TOOLS:
            self.assertEqual(jobs.RESULT_KEYS[page], bg.session_key(page))


class TestJobFunctions(unittest.TestCase):
    def test_report_make_writes_pdf(self):
        from Bio import SeqIO

        from common import report
        gb = Path(__file__).parent / "smoke" / "data" / "aves5.gb"
        recs = list(SeqIO.parse(str(gb), "genbank"))
        out = report.make(recs, "t")
        self.assertIn("<html", out["html"].lower())
        self.assertTrue(out["xlsx"])
        if report._chrome():                    # 5 genomes: the old headless mode never wrote this PDF
            self.assertTrue(out["pdf"] and out["pdf"][:4] == b"%PDF")

    def test_haplo_run(self):
        from mitohaplo.run import analyse_and_build
        aln = {"a": "ACGTACGTAC", "b": "ACGTACGTAA", "c": "ACGAACGTAC", "d": "ACGTACGTAC"}
        r = analyse_and_build(aln, {k: "P" for k in aln}, "none", 1, 10, "complete_deletion", 0.0, True, [],
                              {"method": "MSN"}, key="k")
        self.assertEqual(r["key"], "k")
        self.assertEqual(len(r["analysis"].haplotypes), 3)
        self.assertGreaterEqual(r["network"].n_edges, 2)


if __name__ == "__main__":
    unittest.main()
