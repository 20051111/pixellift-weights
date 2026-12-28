import unittest
from p81_feedback import validate
from p80_pack import MASK


class FeedbackTest(unittest.TestCase):
    def test_masks(self):
        root = "assets/projectred/textures/blocks/"
        for n in ("integration/surface/TIME-0.png", "fabrication/surface/AND/AND-1.png"):
            self.assertTrue(MASK.fullmatch(root + n))
        for n in (
            "integration/surface/base.png",
            "fabrication/surface/AND/base.png",
            "integration/surface/wirematte-OFF.png",
            "integration/demo-0.png",
        ):
            self.assertFalse(MASK.fullmatch(root + n))

    def test_feedback(self):
        ref = dict(
            path="a",
            route="new-item",
            chosen="test",
            method="model",
            source="GTNH",
            result_sha="1",
            input_sha256="2",
            output_sha256="3",
        )
        row = dict(
            ref,
            preference="beta",
            consent=False,
            blind=True,
            issues=[],
            severity="轻微",
            note="",
            score=3,
            at="t",
        )
        self.assertEqual(validate(row, ref), validate(dict(row), ref))
        for k, v in [
            ("score", True),
            ("score", 0),
            ("path", "b"),
            ("consent", "yes"),
            ("input_sha256", "bad"),
            ("preference", "A"),
        ]:
            with self.assertRaises(ValueError):
                validate({**row, k: v}, ref)


if __name__ == "__main__":
    unittest.main()
