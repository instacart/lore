# coding=utf-8
import os
import tempfile
import unittest
import lore
import lore.env


class TestEnv(unittest.TestCase):
    def test_initialization(self):
        self.assertEqual(lore.env.NAME, lore.env.TEST)

    def test_canonicalize_package_name(self):
        self.assertEqual(lore.env.normalize_package_name("zope.interface"), lore.env.normalize_package_name("zope-interface"))


    def test_get_config_preserves_interpolation(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as config_file:
            self.addCleanup(os.unlink, config_file.name)
            config_file.write("[test]\nbase = 17\nvalue = %(base)s\n")

        config = lore.env.get_config(config_file.name)
        self.assertEqual(config.getint("test", "value"), 17)
