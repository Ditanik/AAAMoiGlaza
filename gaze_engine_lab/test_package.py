"""Packaging contract: source-only ZIP, complete runtime imports, offline smoke."""

import ast
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from . import package_lab


RUNTIME_ROOTS = (
    "gaze_engine_lab.__main__",
    "gaze_engine_lab.check",
    "gaze_engine_lab.ov_fetch",
    "gaze_engine_lab.gf_fetch",
    "gaze_engine_lab.smoke_camera",
)
REQUIRED_DESKTOP = {
    "gaze_desktop",
    "gaze_desktop.vision",
    "gaze_desktop.camera_controls",
    "gaze_desktop.calibration",
    "gaze_desktop.models",
}
REQUIRED_RUNTIME = {
    "gaze_engine_lab.__main__",
    "gaze_engine_lab.camera",
    "gaze_engine_lab.runtime",
    "gaze_engine_lab.calibration",
    "gaze_engine_lab.personal",
    "gaze_engine_lab.stage",
    "gaze_engine_lab.ov",
    "gaze_engine_lab.gf",
    "gaze_engine_lab.community",
    "gaze_engine_lab.check",
    "gaze_desktop.vision",
    "gaze_desktop.camera_controls",
    "gaze_desktop.calibration",
    "gaze_desktop.models",
}
FORBIDDEN_SUFFIXES = {
    ".task", ".onnx", ".xml", ".bin", ".pb", ".tflite", ".mnn", ".pt",
    ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle", ".joblib", ".npy",
    ".npz", ".json", ".jsonl", ".csv", ".tsv", ".log", ".sqlite", ".db",
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".wav", ".mp3", ".png",
    ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".pyc", ".pyo", ".zip",
    ".7z", ".exe", ".dll", ".pyd", ".whl",
}
FORBIDDEN_PARTS = {
    "__pycache__", ".git", ".gaze-engine-lab", "profiles", "recordings",
    "weights", "user_data",
}


def _is_local(name):
    return any(name == prefix or name.startswith(prefix + ".")
               for prefix in ("gaze_engine_lab", "gaze_desktop"))


def _module_for(member):
    if not member.endswith(".py"):
        return None
    parts = member[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _local_imports(source, module, available, packages):
    package = module if module in packages else module.rpartition(".")[0]
    tree = ast.parse(source, filename=module)
    targets = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_local(alias.name):
                    targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                if node.level > len(parts):
                    continue
                base_parts = parts[:len(parts) - node.level + 1]
                if node.module:
                    base_parts += node.module.split(".")
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if not _is_local(base):
                continue
            targets.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                candidate = f"{base}.{alias.name}"
                if node.module is None or candidate in available:
                    targets.add(candidate)
    return targets


def _runtime_closure(files, available, packages):
    needed = set()
    pending = list(RUNTIME_ROOTS)
    while pending:
        module = pending.pop()
        if module in needed:
            continue
        needed.add(module)
        member = available.get(module)
        if member is None:
            continue
        source = files[member].decode("utf-8")
        for target in _local_imports(source, module, available, packages):
            if target not in needed:
                pending.append(target)
    return needed


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.zip_path = Path(cls.temp.name) / "gaze_engine_lab.zip"
        package_lab.build(cls.zip_path)
        with ZipFile(cls.zip_path) as archive:
            cls.names = archive.namelist()
            cls.files = {name: archive.read(name) for name in cls.names}
        cls.available = {}
        cls.packages = set()
        for name in cls.names:
            module = _module_for(name)
            if module is None:
                continue
            cls.available[module] = name
            if name.endswith("/__init__.py"):
                cls.packages.add(module)
        cls.needed = _runtime_closure(cls.files, cls.available, cls.packages)

    def test_runtime_imports_are_packaged(self):
        missing = sorted(self.needed - set(self.available))
        self.assertEqual([], missing, "runtime imports missing from ZIP")
        self.assertLessEqual(REQUIRED_RUNTIME, self.needed)
        self.assertLessEqual(REQUIRED_DESKTOP, set(self.available))
        for module in REQUIRED_DESKTOP:
            self.assertIn(self.available[module], self.names)
        for member in ("gaze_engine_lab/Start.cmd", "gaze_engine_lab/requirements.txt"):
            self.assertIn(member, self.names)

    def test_no_weights_profiles_recordings_or_user_data(self):
        allowed_root = {"Start.cmd", "Research-GazeFollower.cmd", "README.md"}
        for name in self.names:
            path = PurePosixPath(name)
            self.assertFalse(path.is_absolute(), name)
            self.assertNotIn("..", path.parts, name)
            self.assertNotIn("\\", name, name)
            self.assertNotIn(":", name, name)
            self.assertNotIn(path.suffix.lower(), FORBIDDEN_SUFFIXES, name)
            self.assertFalse(path.name.lower().startswith(("profile-", "run-", "gaze-")), name)
            for part in path.parts:
                self.assertNotIn(part.lower(), FORBIDDEN_PARTS, name)
            if len(path.parts) == 1:
                self.assertIn(name, allowed_root)
            elif path.parts[0] == "gaze_engine_lab":
                self.assertEqual(len(path.parts), 2, name)
                self.assertTrue(
                    path.suffix.lower() in {".py", ".cmd", ".md"}
                    or name == "gaze_engine_lab/requirements.txt",
                    name,
                )
            elif path.parts[0] == "gaze_desktop":
                self.assertEqual(len(path.parts), 2, name)
                self.assertEqual(path.suffix.lower(), ".py", name)
            else:
                self.fail(f"unexpected archive member: {name}")

        text = b"\n".join(
            value for name, value in self.files.items()
            if name != "gaze_engine_lab/test_package.py"
            and name.endswith((".py", ".cmd", ".md", ".txt"))
        )
        self.assertNotIn(os.path.expanduser("~").encode("utf-8"), text)
        self.assertIsNone(re.search(rb"[A-Za-z]:\\Users\\", text))

    def test_start_wrapper_is_at_zip_root(self):
        self.assertIn("Start.cmd", self.names)
        wrapper = self.files["Start.cmd"].decode("ascii")
        self.assertTrue(wrapper.lstrip().lower().startswith("@echo off"))
        self.assertIn("%~dp0", wrapper)
        self.assertIn("gaze_engine_lab\\Start.cmd", wrapper)
        self.assertIn("%*", wrapper)
        self.assertNotIn(":\\", wrapper)
        self.assertIn("gaze_engine_lab/Start.cmd", self.names)

    def test_offline_import_smoke_from_extracted_zip(self):
        modules = sorted(
            module for module in self.needed
            if module not in {"gaze_engine_lab.__main__", "gaze_engine_lab.smoke_camera"}
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "bundle"
            with ZipFile(self.zip_path) as archive:
                for name in archive.namelist():
                    target = (root / name).resolve()
                    self.assertTrue(target.is_relative_to(root.resolve()), name)
                archive.extractall(root)
            self.assertTrue((root / "Start.cmd").is_file())
            script = "\n".join((
                "import importlib, os, socket, sys",
                "def _offline(*args, **kwargs):",
                "    raise OSError('network disabled in packaging smoke test')",
                "socket.create_connection = _offline",
                "socket.getaddrinfo = _offline",
                "socket.socket.connect = _offline",
                "socket.socket.connect_ex = _offline",
                f"root = os.path.realpath({str(root)!r})",
                "sys.path.insert(0, root)",
                f"for name in {modules!r}:",
                "    module = importlib.import_module(name)",
                "    path = getattr(module, '__file__', None)",
                "    assert path and os.path.realpath(path).startswith(root + os.sep), (name, path)",
                "print('smoke-ok')",
            ))
            result = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            self.assertEqual(
                result.returncode, 0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertEqual(result.stdout.strip().splitlines()[-1], "smoke-ok")


if __name__ == "__main__":
    unittest.main()
