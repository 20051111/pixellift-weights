"""Synthetic tests; no pretrained weights or game files are required."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from p3_reuse import Template, reuse, nn, classify
from p3_pack import export, identity, from_library, sha


class Engine:
    def __init__(self):
        self.calls = 0

    def mode(self, n):
        return "static"

    def __call__(self, inputs):
        self.calls += len(inputs)
        return {n: nn(x) for n, x in inputs.items()}


def sample():
    x = np.zeros((16, 16, 4), dtype="uint8")
    x[4:10, 3:12] = [120, 60, 40, 255]
    x[5:8, 4:10] = [240, 155, 80, 255]
    return x


class P3(unittest.TestCase):
    def test_transfer(self):
        x = sample()
        target = x.copy()
        target[:, :, :3] = target[:, :, [2, 1, 0]]
        y = nn(x)
        y[10, 7] = x[5, 4]
        t = Template.extract(x, y)
        np.testing.assert_array_equal(t.apply(x), y)
        rendered = t.apply(target)
        np.testing.assert_array_equal(rendered[10, 7], target[5, 4])
        np.testing.assert_array_equal(rendered[:, :, 3], y[:, :, 3])
        y[10, 7] = [1, 2, 3, 255]
        with self.assertRaises(ValueError):
            Template.extract(x, y)

    def test_cache_and_states(self):
        x = sample()
        prefix = "assets/gregtech/textures/blocks/"
        a = {prefix + "iconsets/MACHINE_HV_" + f + ".png": x for f in ("SIDE", "TOP", "BOTTOM")}
        for suffix in ("", "_ACTIVE", "_ACTIVE_GLOW"):
            a[prefix + "basicmachines/example/OVERLAY_SIDE" + suffix + ".png"] = x
        a[prefix + "iconsets/MACHINE_EV_SIDE.png"] = x
        e = Engine()
        result, _, _ = identity(a, e)
        self.assertEqual(e.calls, 5)
        self.assertEqual(set(result), set(a))

    def test_shadow_and_conflict(self):
        x = sample()
        names = ["assets/domain/textures/items/" + s + "_ingot.png" for s in ("a", "b")]
        y = x.copy()
        y[6, 7] = 0
        e = Engine()
        reuse(dict(zip(names, [x, y])), e.mode, e)
        self.assertEqual(e.calls, 2)
        self.assertFalse(classify("assets/minecraft/textures/items/fishing_rod.png"))

    def test_no_colour_borrowing(self):
        x = sample()
        y = x.copy()
        y[:, :, :3] = y[:, :, [2, 1, 0]]
        names = ["assets/domain/textures/items/" + s + "_ingot.png" for s in ("a", "b")]
        e = Engine()
        out, records, _ = reuse(dict(zip(names, [x, y])), e.mode, e)
        self.assertEqual(e.calls, 1)
        np.testing.assert_array_equal(out[names[1]], nn(y))
        self.assertEqual(records[names[1]][1], "palette")

    def test_ambiguous_bank(self):
        x = sample()
        y = nn(x)
        changed = y.copy()
        changed[10, 7] = x[5, 4]
        a, b, c = ["assets/domain/textures/items/" + v + "_ingot.png" for v in "abc"]
        engine = Engine()
        engine.weights = {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entries = {}
            for name, out in [(a, y), (b, changed)]:
                template = Template.extract(x, out)
                path = root / (sha(name.encode()) + ".npz")
                np.savez(path, low=x, indices=template.index, alpha=template.mask)
                entries[name] = sha(path.read_bytes())
            index = dict(templates=entries, weights={}, assignments={c: [sha(x.tobytes()), b]})
            (root / "index.json").write_text(json.dumps(index))
            out, _, _ = from_library(root, {c: x}, engine)
            np.testing.assert_array_equal(out[c], changed)
            self.assertEqual(engine.calls, 0)
            other = x[:, :, [2, 1, 0, 3]].copy()
            out, _, _ = from_library(root, {c: other}, engine)
            np.testing.assert_array_equal(out[c], nn(other))
            self.assertEqual(engine.calls, 1)

    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "input.zip"
            dest = Path(d) / "out"
            buf = io.BytesIO()
            Image.fromarray(sample()).save(buf, format="PNG")
            a = "assets/gregtech/textures/blocks/iconsets/MACHINE_LV_"
            with ZipFile(file, "w") as z:
                for suffix in ["TOP", "SIDE", "BOTTOM"]:
                    z.writestr(a + suffix + ".png", buf.getvalue())
                z.writestr(a + "TOP.png.mcmeta", b"{}")
                for extra in ("items/gui", "gui/items", "blocks/ctm/items"):
                    z.writestr("assets/test/textures/" + extra + "/iron_ingot.png", buf.getvalue())
            e = Engine()
            export(file, dest, "identity", e)
            self.assertEqual(e.calls, 1)
            with ZipFile(dest / "sprites.zip") as z:
                self.assertEqual(set(z.namelist()), {a + "SIDE.png", a + "BOTTOM.png"})
            with self.assertRaises(FileExistsError):
                export(file, dest, "identity", e)


if __name__ == "__main__":
    unittest.main()
