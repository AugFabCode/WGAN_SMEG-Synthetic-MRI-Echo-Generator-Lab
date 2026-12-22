import csv
import json
from pathlib import Path
import tempfile
import unittest

from echo_gen_inference import PROFILE, inventory, prepare_request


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
