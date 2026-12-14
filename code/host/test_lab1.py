"""Offline regression tests for device evidence and participant loss."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from federation import LoggedAvg, FedAvg
from verify import verify

RESULTS = Path(__file__).resolve().parents[2] / "results"


class LabTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_submitted_runs(self):
        for name in ("sim04", "esp04", "esp04_repeat", "loss04"):
            with self.subTest(run=name), redirect_stdout(io.StringIO()):
                verify(RESULTS/name)

    def test_modified_evidence_rejected(self):
        for old,new in [("fits=3\n","fits=9\n"), ("op=getw","op=data"),
                        ("< W ","< W A"), ("op=eval","op=oops")]:
            with self.subTest(change=old):
                shutil.copytree(RESULTS/"esp04",self.out,dirs_exist_ok=True)
                path = self.out/"usb.log"
                text = path.read_text()
                self.assertIn(old,text)
                path.write_text(text.replace(old,new,1))
                with self.assertRaises((SystemExit, ValueError, AssertionError)), redirect_stdout(io.StringIO()):
                    verify(self.out)

    def test_missing_board_never_replaced(self):
        strategy = LoggedAvg()
        strategy.hardware, strategy.count, strategy.out = True, 4, self.out
        replies = [SimpleNamespace(has_error=lambda:False,
                    content={"metrics":{"client":i,"serial":0}}) for i in (1,2,3)]
        with self.assertRaisesRegex(RuntimeError,"ESP32 unavailable"):
            strategy.aggregate_train(2,replies)
        record = json.loads((self.out/"failures.jsonl").read_text())
        self.assertEqual(record["missing"],[0])
        self.assertEqual(record["timeouts"],1)

    def test_quorum_required(self):
        strategy = LoggedAvg()
        strategy.hardware, strategy.count, strategy.out = False, 4, self.out
        with patch.object(FedAvg,"aggregate_train") as fedavg:
            with self.assertRaisesRegex(RuntimeError,"Insufficient"):
                strategy.aggregate_train(2,[])
            fedavg.assert_not_called()


if __name__=="__main__":
    unittest.main()

