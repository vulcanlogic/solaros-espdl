from pathlib import Path
import tempfile
import unittest
from espdl_test_paths import REPO
import patch_espdl as overlay

class EspdlOverlayTest(unittest.TestCase):
    def test_worker_overlay_is_repeatable_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            component = Path(directory)
            source = component / "dl/module/src/dl_module_base.cpp"
            header = component / "dl/module/include/dl_module_base.hpp"
            source.parent.mkdir(parents=True)
            header.parent.mkdir(parents=True)
            original = (REPO / "tests/worker_base.cpp").read_text()
            source.write_text(original)
            header.write_text("void module_forward_dual_core(Module *op, void *args1, void *args2);")
            overlay.patch_workers(component)
            first = source.read_text()
            overlay.patch_workers(component)
            self.assertEqual(source.read_text(), first)
            self.assertEqual(source.with_name("solar_os_dl_workers.inc").read_bytes(),
                (REPO / "scripts/espdl/worker_runtime.inc").read_bytes())
            self.assertIn("void module_workers_release();", header.read_text())
            header.write_text("void module_forward_dual_core(Module *op, void *args1, void *args2);")
            overlay.patch_workers(component)
            self.assertIn("void module_workers_release();", header.read_text())
            source.write_text(original.replace("kWorkerStackBytes = 2048", "kWorkerStackBytes = 4096"))
            with self.assertRaisesRegex(ValueError, "review overlay"):
                overlay.patch_workers(component)

    def test_kernel_placement_preserves_instructions_and_other_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            component = Path(directory)
            source = component / "dl/base/isa/tie728/kernel.S"
            other = component / "dl/base/isa/other/kernel.S"
            for path in (source, other):
                path.parent.mkdir(parents=True)
                path.write_text("    .section .iram1\n    EE.ZERO.QACC\n    # .section .iram1\n")
            original = source.read_text()
            overlay.patch_flash_kernels(component)
            self.assertIn("EE.ZERO.QACC", source.read_text())
            self.assertIn("# .section .iram1", source.read_text())
            self.assertEqual(other.read_text(), original)
            first = source.read_text()
            overlay.patch_flash_kernels(component)
            self.assertEqual(source.read_text(), first)
            overlay.patch_flash_kernels(component, "iram")
            self.assertEqual(source.read_text(), original)

    def test_overlay_rejects_version_and_source_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            component = Path(directory)
            manifest = component / "idf_component.yml"
            manifest.write_text('version: "3.3.12"\n')
            with self.assertRaisesRegex(ValueError, "pinned version"):
                overlay.patch(component)
            manifest.write_text('version: 3.3.13\n')
            header = component / "dl/model/include/dl_model_base.hpp"
            header.parent.mkdir(parents=True)
            header.write_text("    Model() { unexpected(); }\n")
            with self.assertRaisesRegex(ValueError, "review overlay"):
                overlay.patch(component)
            header.write_text(overlay.OLD)
            overlay.replace(header, overlay.OLD, overlay.NEW)
            overlay.replace(header, overlay.OLD, overlay.NEW)
            self.assertEqual(header.read_text(), overlay.NEW)
