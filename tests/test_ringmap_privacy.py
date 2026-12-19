"""The One RingMap jobs: each session lists only its own jobs, and job IDs cannot leave the jobs folder."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ringmap import jobs, ui


class Privacy(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name)
        for d in ("jobs/20261201-210504-bd4a3c", "other/x"):
            (root / d).mkdir(parents=True)
            (root / d / "status.json").write_text(json.dumps({"state": "done", "label": "secret"}))
        p = mock.patch.object(jobs, "JOBS_DIR", root / "jobs")
        p.start()
        self.addCleanup(p.stop)

    def test_ids(self):
        self.assertEqual(jobs.read_status("20261201-210504-bd4a3c")["state"], "done")
        for bad in ("../other/x", "..", ".", "", "/etc", "a/b", "a\n", None):
            self.assertIsNone(jobs.read_status(bad), bad)

    def test_only_own_jobs(self):
        st = mock.MagicMock()
        st.session_state.get.return_value = False
        st.text_input.return_value = ""
        st.toggle.return_value = True
        with mock.patch.object(ui, "st", st), mock.patch.object(ui, "_my_jobs", return_value=[]), \
                mock.patch.object(ui, "_job_detail") as detail:
            ui._jobs_body()
        st.dataframe.assert_not_called()
        detail.assert_not_called()


if __name__ == "__main__":
    unittest.main()
