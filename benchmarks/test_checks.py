import unittest
from copy import deepcopy

from checks import parse_trace, regressions


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        self.old = {
            "input": "abc",
            "errors": {"full": 4, "eye": 7, "flat": 0},
            "bytes": 10000,
            "ms": {"total": 100},
        }
        self.new = deepcopy(self.old)

    def test_local_regression_survives_better_average(self):
        self.new["errors"].update(full=3.0, eye=7.4)
        self.assertEqual(regressions(self.old, self.new), ["eye"])

    def test_noise_floor_and_size(self):
        self.new["errors"].update(flat=0.1, eye=7.2)
        self.new["bytes"] = 11600
        self.assertEqual(regressions(self.old, self.new), ["bytes"])

    def test_only_gate_timings_on_request(self):
        self.new["ms"]["total"] = 130
        self.assertEqual(regressions(self.old, self.new), [])
        self.assertEqual(regressions(self.old, self.new, 20), ["total ms"])

    def test_incompatible_inputs_and_missing_crops(self):
        self.new["input"] = "def"
        with self.assertRaises(ValueError):
            regressions(self.old, self.new)
        self.new["input"] = "abc"
        self.new["errors"].pop("eye")
        with self.assertRaises(ValueError):
            regressions(self.old, self.new)

    def test_windows_path_and_optional_stages(self):
        ms, counts = parse_trace(
            r"C:\my photos\source.png: decode 0.5ms, segment 1.0ms, svg 0.0ms, total 2.3ms"
            " | Photo 32x32 colors 4 regions 9 paths 8 cubic 16 line 5 gradients 3"
        )
        self.assertEqual(ms["total"], 2.3)
        self.assertEqual(counts["gradients"], 3)
        with self.assertRaises(ValueError):
            parse_trace("missing stats | Photo 32x32")
