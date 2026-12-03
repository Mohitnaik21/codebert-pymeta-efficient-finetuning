"""Public evidence checks requiring no dataset, weights, or GPU."""
import importlib.util
import unittest
from pathlib import Path


class PublicResultsTests(unittest.TestCase):
    def test_aggregate_contract(self):
        path = Path(__file__).resolve().parents[1] / "scripts/verify_public_results.py"
        spec = importlib.util.spec_from_file_location("verify_public_results", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        summary = module.verify()
        self.assertEqual(summary["validation_points"], 1755)
        self.assertEqual(summary["protected_test_rows_per_run"], 4853)


if __name__ == "__main__":
    unittest.main()

