import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from echo_gen_inference import (PROFILE, digest, inventory, prepare_request,
                                ms_ssim_protocol)
from echo_gen_inference_worker import validate_slice_size, compute_ms_ssim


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
        self.assertEqual(request["ms_ssim_scales"], 4)
        for scales in (2, 3, 4, 5):
            self.assertEqual(prepare_request(self.root, dict(payload, ms_ssim_scales=scales))["ms_ssim_scales"], scales)
        for scales in (1, 6, True, 4.0, "4", None):
            with self.assertRaisesRegex(ValueError, "MS-SSIM scales"):
                prepare_request(self.root, dict(payload, ms_ssim_scales=scales))
        for split in ("training","test"):
            with self.assertRaises(ValueError):
                prepare_request(self.root,dict(payload,split=split))
        with self.assertRaises(ValueError):
            prepare_request(self.root,dict(payload,top_n=0))
        self.assertEqual(prepare_request(self.root,dict(payload,top_n=1))["top_n"],1)

    def test_calibration_requires_matching_protocol(self):
        from echo_gen_extrapolation_benchmark import METRICS
        payload = {"runs": [{"run": "run", "modality": "magnitude"}],
                   "ranges": {"magnitude": [0, 2]},
                   "calibration": {"version": "test", "source_split": "external",
                                   "frozen": True, "bounds": {"magnitude": {k: [0, 1] for k in METRICS}}}}
        with self.assertRaisesRegex(ValueError, "metric_protocol"):
            prepare_request(self.root, payload)
        payload["calibration"]["metric_protocol"] = ms_ssim_protocol(5)["id"]
        with self.assertRaisesRegex(ValueError, "metric_protocol"):
            prepare_request(self.root, payload)
        payload["calibration"]["metric_protocol"] = ms_ssim_protocol(4)["id"]
        self.assertEqual(prepare_request(self.root, payload)["ms_ssim_scales"], 4)

    def test_duplicate_run_rejected(self):
        item = {"run":"run","modality":"magnitude"}
        with self.assertRaises(ValueError):
            prepare_request(self.root,{"runs":[item,item],"ranges":{"magnitude":[0,2]}})


class MsSsimProtocolTests(unittest.TestCase):
    def test_fixed_weights_and_scale_geometry(self):
        for scales, minimum in ((2, 22), (3, 44), (4, 88), (5, 176)):
            with self.subTest(scales=scales):
                protocol = ms_ssim_protocol(scales)
                self.assertEqual(protocol["downsamplings"], scales - 1)
                self.assertEqual(protocol["min_slice_size"], minimum)
                self.assertEqual(len(protocol["power_factors"]), scales)
                self.assertAlmostEqual(sum(protocol["power_factors"]), 1., places=3)
                validate_slice_size((max(32, minimum), 200), protocol)
                with self.assertRaisesRegex(ValueError, "too small"):
                    validate_slice_size((minimum - 1, 200), protocol)
        with self.assertRaisesRegex(ValueError, "LPIPS"):
            validate_slice_size((31, 64), ms_ssim_protocol(2))
        self.assertNotEqual(ms_ssim_protocol(4)["id"], ms_ssim_protocol(5)["id"])

    def test_tensorflow_call_uses_selected_weights(self):
        tf = Mock()
        # Mock indexing of batch/channel axes, without importing ML dependencies.
        from unittest.mock import MagicMock
        x, y = MagicMock(), MagicMock()
        protocol = ms_ssim_protocol(4)
        compute_ms_ssim(tf, x, y, protocol)
        tf.image.ssim_multiscale.assert_called_once_with(
            x[None, ..., None], y[None, ..., None], max_val=1.,
            power_factors=protocol["power_factors"], filter_size=11, filter_sigma=1.5)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow unavailable")
    def test_tensorflow_native_patch_numerics(self):
        import numpy as np
        import tensorflow as tf
        rng = np.random.default_rng(42)
        for scales, size in ((2, 32), (3, 64), (4, 96), (5, 176)):
            with self.subTest(scales=scales):
                x = rng.random((size, size), dtype=np.float32)
                y = 0.8 * x + 0.1
                protocol = ms_ssim_protocol(scales)
                with tf.device("/CPU:0"):
                    identical = float(compute_ms_ssim(tf, x, x, protocol).numpy()[0])
                    different = float(compute_ms_ssim(tf, x, y, protocol).numpy()[0])
                self.assertAlmostEqual(identical, 1., places=5)
                self.assertTrue(0 <= different < identical)


if __name__ == "__main__":
    unittest.main()
