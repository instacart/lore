from __future__ import absolute_import

import importlib
import os.path
import pkgutil
import runpy
import sys
import types
from unittest import TestCase

try:
    from unittest import mock
except ImportError:
    import mock


class FlaskDouble(object):
    def __init__(self, name):
        self.routes = {}

    def add_url_rule(self, path, view_func):
        self.routes[path] = view_func

    def route(self, path):
        def register(func):
            self.add_url_rule(path, func)
            return func
        return register


class TimerDouble(object):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def module(module_name, **fields):
    result = types.ModuleType(module_name)
    vars(result).update(fields)
    return result


class WebModelDiscoveryTest(TestCase):
    def exercise_discovery(self, genuine):
        loaded = []
        env = module('lore.env', APP='testapp', require=lambda values: None)
        util = module('lore.util', timer=lambda label: TimerDouble())
        deps = module('lore.dependencies', PANDAS=['pandas'], FLASK=['flask'])
        lore = module('lore', env=env, util=util, dependencies=deps)
        lore.__path__ = []
        flask = module('flask', Flask=FlaskDouble, request=None)

        class Base(object):
            pass

        class TrainedModel(Base):
            @classmethod
            def load(cls):
                loaded.append(cls)
                return module('model', name='example')

        class Other(object):
            pass

        source = module('testapp.models.example', Other=Other)
        if genuine:
            source.TrainedModel = TrainedModel

        def import_app(name):
            self.assertEqual(name, source.__name__)
            if genuine:
                # Importing a genuine app model imports its base first.
                base = module('lore.models.base', Base=Base)
                sys.modules[base.__name__] = base
                lore.models = module('lore.models', base=base)
            return source

        modules = {'lore': lore, 'lore.env': env, 'lore.util': util,
                   'flask': flask, 'pandas': module('pandas')}
        filename = os.path.join(os.path.dirname(__file__), '..', '..',
                                'lore', 'www', '__init__.py')
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            pkgutil, 'iter_modules', return_value=[(None, 'example', False)]
        ), mock.patch.object(importlib, 'import_module', side_effect=import_app):
            sys.modules.pop('lore.models.base', None)
            app = runpy.run_path(filename)['app']
            self.assertEqual(app.routes['/']().splitlines()[0], 'Hello testapp!')
            if not genuine:
                self.assertNotIn('lore.models.base', sys.modules)
        return app.routes, loaded

    def test_unrelated_classes_do_not_load_optional_model_stack(self):
        routes, seen = self.exercise_discovery(genuine=False)
        self.assertEqual(set(routes), {'/'})
        self.assertEqual(seen, [])

    def test_real_model_still_loads_and_registers_prediction_route(self):
        routes, seen = self.exercise_discovery(genuine=True)
        self.assertEqual(set(routes), {'/', '/example.TrainedModel/predict.json'})
        self.assertEqual(len(seen), 1)
