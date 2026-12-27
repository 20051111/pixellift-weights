"""Unit checks only. No training steps, account access, or downloaded assets."""

import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import torch
from p4_data import ROOT, checked, manifests, net8
from p4_model import CONFIG, forward, objective, sample, metrics
from p4_train import require_gpu, save


class TestP4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(405)

    def test_colab_gate(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CPU training disabled"):
                require_gpu()

    def test_pinned_splits(self):
        data = manifests()
        self.assertEqual(
            [sum(r["route"] != "bypass" for r in rows) for rows in data.values()], [9186, 1151]
        )
        with self.assertRaises(ValueError):
            checked(b"foo", "bad")

    def test_sample_sync(self):
        x = torch.rand(6, 4, 16, 16)
        rows = [dict(tile=True, weight="1") for i in range(6)]
        data = rows, x, torch.nn.functional.interpolate(x, scale_factor=2)
        _, x, y = sample(data, 1, {"mirror": True}, "cpu")
        torch.testing.assert_close(x, y[:, :, ::2, ::2])
        self.assertEqual(metrics(y, y)["mae"].sum(), 0)

    def test_wrap(self):
        net = net8.Artist(12, 1).eval()
        x = torch.rand(2, 4, 16, 16)
        x[:, 3] = 1
        with torch.no_grad():
            out, _ = forward(net, x, [{"tile": True}, {"tile": False}], {"wrap": True})
            rolled, _ = forward(net, x[:1].roll(2, 2), [{"tile": True}], {"wrap": True})
            plain, _ = forward(net, x, [{}, {}], {})
            for i, t in enumerate(out):
                torch.testing.assert_close(
                    t[:1].roll(2 if i == 1 else 4, -2), rolled[i], atol=1e-4, rtol=1e-4
                )
                torch.testing.assert_close(t[1], plain[i][1])

    def test_synthetic_gradient(self):
        # Only differentiate w.r.t. the synthetic input. No parameter updates.
        net = net8.Artist(12, 1).eval().requires_grad_(False)
        x = torch.rand(2, 4, 16, 16)
        x[:, 3] = 1
        x[0, :, :6] = 0
        x.requires_grad_(True)
        pred, y = forward(net, x, [{}, {}], {})
        cost = objective(pred, x, y.detach(), CONFIG["experiments"]["axis"], 0.1)
        (dx,) = torch.autograd.grad(cost, x)
        self.assertTrue(torch.isfinite(dx).all())

    def test_notebook(self):
        nb = json.loads((ROOT / "code/v9/PixelLift-P5.ipynb").read_text())
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "P5", "exec")

    def test_atomic_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "last.pt"
            save(f, {"step": 32})
            self.assertEqual(torch.load(f, weights_only=True)["step"], 32)


if __name__ == "__main__":
    unittest.main()
