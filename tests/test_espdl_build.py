import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
from espdl_test_paths import ROOT, REPO

spec = importlib.util.spec_from_file_location('espdl_build', REPO / 'packages/espdl/build.py')
BUILD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BUILD)

class EspdlLibraryToolsTest(unittest.TestCase):
    def sdk(self, root, sources):
        for name in ('esp-idf/espressif__esp-dl/libespressif__esp-dl.a',
                     'esp-idf/espdl_schema/libespdl_schema.a'):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        entries = [{'file': source, 'command': 'xtensa-esp32s3-elf-g++ -c ' + source}
                   for source in sources]
        (root / 'compile_commands.json').write_text(json.dumps(entries))
        return entries

    def test_sdk_preparation_uses_private_full_backend_and_archive_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'flavors').mkdir()
            original = (ROOT / 'flavors/full.toml').read_text()
            (root / 'flavors/full.toml').write_text(original)
            cached = root / '.pio/espdl-sdk/build/test-s3'
            def configure(command, **kwargs):
                if command[0] == '/sdk/cmake':
                    return types.SimpleNamespace(returncode=0)
                self.assertEqual(command[-2:], ['-t', 'envdump'])
                cached.mkdir(parents=True)
                (cached / 'CMakeCache.txt').write_text('CMAKE_COMMAND:INTERNAL=/sdk/cmake\n')
                (cached / 'project_description.json').write_text(json.dumps({'idf_path': '/selected/idf'}))
                return types.SimpleNamespace(returncode=0)
            lock = mock.Mock()
            with mock.patch.object(BUILD, 'ROOT', root), \
                 mock.patch.dict(os.environ, {'SOLAR_OS_FLAVOR': 'writerdeck',
                     'SOLAR_OS_BOARD': 'wrong-board', 'PLATFORMIO_BUILD_DIR': '/wrong-build',
                     'SOLAROS_PIO': sys.executable}), \
                 mock.patch.dict(sys.modules, {'solaros_build_lock':
                     types.SimpleNamespace(acquire_project_build_lock=lock)}), \
                 mock.patch.object(BUILD.subprocess, 'run', side_effect=configure) as run:
                self.assertEqual(BUILD.prepare_sdk('test-s3'), cached)
                config_env = run.call_args_list[0].kwargs['env']
                self.assertEqual(config_env['SOLAR_OS_FLAVOR'], 'full')
                self.assertNotIn('SOLAR_OS_BOARD', config_env)
                self.assertEqual(config_env['PLATFORMIO_BUILD_DIR'], str(cached.parent))
                self.assertEqual(run.call_args_list[1].kwargs['env']['IDF_PATH'], '/selected/idf')
                self.assertEqual(run.call_args_list[1].args[0], ['/sdk/cmake', '--build',
                    str(cached), '--target', '__idf_espressif__esp-dl', '__idf_espdl_schema'])
                lock.assert_called_once_with(root, 'test-s3')
            self.assertEqual((root / 'flavors/full.toml').read_text(), original)
            self.assertIn('inference_backend = true', (root / '.pio/espdl-sdk/full.toml').read_text())

    def test_sdk_command_selection_accepts_adapter_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = self.sdk(root, ['solar_os_inference_espdl.cpp'])
            self.assertEqual(BUILD.load_sdk_commands(root), (entries, entries[0]))
            entries = self.sdk(root, ['dl_model_base.cpp'])
            self.assertEqual(BUILD.load_sdk_commands(root), (entries, entries[0]))

    def test_incomplete_or_external_only_sdk_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Omit --sdk-build-dir'):
                BUILD.load_sdk_commands(root)
            self.sdk(root, ['solar_os_inference_backend.c'])
            with self.assertRaisesRegex(ValueError, 'enable inference_backend'):
                BUILD.load_sdk_commands(root)
