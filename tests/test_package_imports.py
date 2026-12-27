import importlib
import unittest


class PackageImportTests(unittest.TestCase):
    def test_prediction_modules_import_from_project_root(self):
        for module_name in (
            "src.predict_baseline",
            "src.add_prediction_intervals",
        ):
            with self.subTest(module=module_name):
                self.assertIsNotNone(importlib.import_module(module_name))


if __name__ == "__main__":
    unittest.main()
