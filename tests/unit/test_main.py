import unittest
import sys
from lore.util import suppress_stdout


class TestImport(unittest.TestCase):
    def test_import(self):
        # make sure this at least gets loaded
        import lore.__main__
        self.assertTrue(True)


class TestFitArgs(unittest.TestCase):
    def test_wrapped_method_keeps_receiver_and_defaults(self):
        from functools import wraps
        from lore.__main__ import _get_valid_fit_args

        def decorate(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper

        class Model(object):
            @decorate
            def fit(self, data, epochs=2):
                pass

        spec = _get_valid_fit_args(Model().fit)
        self.assertEqual(spec.args, ['self', 'data', 'epochs'])
        self.assertEqual(spec.defaults, (2,))


class TestTask(unittest.TestCase):
    def test_task(self):
        import lore.__main__

        args = ('task', 'tests.mocks.tasks.EchoTask', '--arg1', 'true')
        with suppress_stdout():
            if sys.version_info[0] == 2:
                lore.__main__.main(args)
                self.assertTrue(True)
            else:
                with self.assertLogs('lore.__main__') as log:
                    lore.__main__.main(args)
                    self.assertEqual(log.output, [
                        "INFO:lore.__main__:starting task: " +
                        "tests.mocks.tasks.EchoTask {'arg1': 'true'}"
                    ])
