"""Tests for products/datapaths.py -- the WP7 data-root single source."""

import os
import tempfile
import unittest
from pathlib import Path

from products import datapaths


class DataRootTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get(datapaths.ENV_VAR)

    def tearDown(self):
        if self._old is None:
            os.environ.pop(datapaths.ENV_VAR, None)
        else:
            os.environ[datapaths.ENV_VAR] = self._old

    def test_default_is_repo_or_install_data_dir(self):
        # Source checkout: <repo>/data; installed wheel: <site-packages>/data
        # (shipped by [tool.setuptools.package-data]); both equal repo_root()/data.
        self.assertEqual(datapaths.data_root(), datapaths.repo_root() / "data")
        self.assertEqual(datapaths.data_path("zemax", "sensitivity_zemax.json"),
                         datapaths.data_root() / "zemax" / "sensitivity_zemax.json")

    def test_packaged_versioned_data_is_present(self):
        # The small, label-bearing files that every install must ship.
        expected = (
            (("zemax", "sensitivity_zemax.json"), "sensitivity_zemax.json"),
            (("zemax", "sensitivity_zemax_full.json"),
             "sensitivity_zemax_full.json"),
            (("fea_cases", "manifest.json"), "manifest.json"),
        )
        for parts, name in expected:
            path = datapaths.data_path(*parts)
            self.assertTrue(path.is_file(), "missing packaged data: %s" % path)
            self.assertEqual(path.name, name)

    def test_tel_data_dir_override(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ[datapaths.ENV_VAR] = td
            self.assertEqual(datapaths.data_root(), Path(td))
            self.assertEqual(datapaths.data_path("zemax", "x.json"),
                             Path(td) / "zemax" / "x.json")
            # writes follow an explicitly provided external data tree
            self.assertEqual(datapaths.write_data_root(), Path(td))
            os.environ.pop(datapaths.ENV_VAR, None)
        # the override is not cached: without the env var we are back to repo data
        self.assertEqual(datapaths.data_root(), datapaths.repo_root() / "data")

    def test_blank_env_falls_back(self):
        os.environ[datapaths.ENV_VAR] = "   "
        self.assertEqual(datapaths.data_root(), datapaths.repo_root() / "data")


if __name__ == "__main__":
    unittest.main()
