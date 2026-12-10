from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.windows.desktop_update import VERSION_FILE, stage_package
from tools.windows.package_release import write_portable_zip


class PortableUpdateTest(unittest.TestCase):
    def test_portable_package_and_legacy_source_entries(self):
        files = {
            VERSION_FILE: "0.4.2", "FlowHMR.exe": "launcher", "models/README.md": "models",
            "app.py": "app", "runtime/python.exe": "python", "runtime/pythonw.exe": "pythonw",
            "tools/web/index.html": "web", "tools/web/static/js/update.js": "update",
            "tools/windows/desktop_launcher.pyw": "launcher", "tools/windows/desktop_update.py": "updater",
        }
        source_only = {".github/workflows/pr-size.yml": "workflow", "tests/test_example.py": "test"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stage"
            archive = root / "portable.zip"
            for name, contents in (files | source_only).items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents)
            write_portable_zip(stage, archive)
            with ZipFile(archive, "a") as bundle:
                self.assertEqual(set(bundle.namelist()), {"FlowHMR/" + name for name in files})
                for name, contents in source_only.items():
                    bundle.writestr("FlowHMR/" + name, contents)
            ready = root / "ready"
            ready.mkdir()
            stage_package(archive, ready, "0.4.2", lambda: None)
            staged = ready / "files"
            self.assertEqual({p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()},
                             files.keys() - {"FlowHMR.exe", "models/README.md"})
            self.assertEqual((ready / "targets.txt").read_text().splitlines(),
                             ["app.py", "runtime/python.exe", "runtime/pythonw.exe", "tools", VERSION_FILE])

    def test_protected_runtime_is_rejected_during_packaging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "stage/runtime/environments/cu121/custom.txt"
            path.parent.mkdir(parents=True)
            path.touch()
            with self.assertRaisesRegex(ValueError, "Unexpected program update path"):
                write_portable_zip(root / "stage", root / "portable.zip")
