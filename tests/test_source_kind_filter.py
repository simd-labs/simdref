"""Tests for the --source-kind filter plumbing.

Exercises the low-level helpers rather than spinning the full CLI so tests
stay fast and deterministic.
"""

from __future__ import annotations

import unittest

from simdref.queries import filter_arch_details_by_source_kind


class SourceKindFilterTests(unittest.TestCase):
    DETAILS = {
        "skl": {"source_kind": "measured", "latencies": [{"cycles": "4"}]},
        "n1": {"source_kind": "modeled", "latencies": [{"cycles": "2"}]},
        "legacy": {"latencies": [{"cycles": "5"}]},  # no source_kind -> measured
    }

    def test_any_returns_all(self):
        self.assertEqual(
            set(filter_arch_details_by_source_kind(self.DETAILS, "any")),
            set(self.DETAILS),
        )

    def test_empty_string_returns_all(self):
        self.assertEqual(
            set(filter_arch_details_by_source_kind(self.DETAILS, "")),
            set(self.DETAILS),
        )

    def test_measured_includes_legacy(self):
        self.assertEqual(
            set(filter_arch_details_by_source_kind(self.DETAILS, "measured")),
            {"skl", "legacy"},
        )

    def test_modeled_isolates_modeled_rows(self):
        self.assertEqual(
            set(filter_arch_details_by_source_kind(self.DETAILS, "modeled")),
            {"n1"},
        )


if __name__ == "__main__":
    unittest.main()
