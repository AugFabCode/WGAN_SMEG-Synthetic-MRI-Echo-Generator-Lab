import csv
import hashlib
import os
import subprocess
import sys
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from echo_gen_inference import PROFILE, digest, inventory, prepare_request


class InferenceInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        model = self.root / "models" / PROFILE / "magnitude"
        history = self.root / "training" / PROFILE / "magnitude"
        model.mkdir(parents=True)
        history.mkdir(parents=True)
        (model / "configuration_run.json").write_text(json.dumps({"RUN_NAME":"run"}))
        for epoch in (1, 2, 3):
            (model / f"generator_run_epoch{epoch:03d}.weights.h5").write_bytes(str(epoch).encode())
        with (history / "history_run.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch","g_total","batches"])
            writer.writerows([(1,2.0,5),(2,-1.0,5),(3,"nan",5),(4,-2.0,5)])

    def test_digest_without_python311_file_digest(self):
        path = self.root / "checkpoint.weights.h5"
        # Exercise empty, small and multi-chunk files without the 3.11 API.
        for data in (b"", b"abc", b"0123456789" * 250000):
            with self.subTest(size=len(data)):
                path.write_bytes(data)
                with patch.dict(hashlib.__dict__):
                    hashlib.__dict__.pop("file_digest", None)
                    self.assertEqual(digest(path), hashlib.sha256(data).hexdigest())

    def test_inference_action_accepted_by_shared_config(self):
        env = dict(os.environ, ECHO_GEN_PROJECT_ROOT=str(self.root),
                   ECHO_GEN_ACTION="inference")
        env.pop("ECHO_GEN_CONFIG", None)
        result = subprocess.run(
            [sys.executable, "-c",
             "import echo_gen_config as c; assert c.PIPELINE_ACTION == 'inference'"],
            cwd=Path(__file__).resolve().parent, env=env,
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_inventory_uses_saved_finite_generator_losses(self):
        group = inventory(self.root)[0]
        self.assertEqual([x["epoch"] for x in group["candidates"]],[2,1])

    def test_default_and_validation_only(self):
        payload = {"runs":[{"run":"run","modality":"magnitude"}],
                   "ranges":{"magnitude":[0,2]}}
        request = prepare_request(self.root,payload)
        self.assertEqual(request["top_n"],10)
        self.assertEqual(len(request["tasks"]),7)
        for split in ("training","test"):
            with self.assertRaises(ValueError):
                prepare_request(self.root,dict(payload,split=split))
        with self.assertRaises(ValueError):
            prepare_request(self.root,dict(payload,top_n=0))
        self.assertEqual(prepare_request(self.root,dict(payload,top_n=1))["top_n"],1)

    def test_duplicate_run_rejected(self):
        item = {"run":"run","modality":"magnitude"}
        with self.assertRaises(ValueError):
            prepare_request(self.root,{"runs":[item,item],"ranges":{"magnitude":[0,2]}})


if __name__ == "__main__":
    unittest.main()
