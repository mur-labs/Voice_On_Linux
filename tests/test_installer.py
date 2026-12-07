"""Isolated unit and integration tests for IBus XML, wrapper scripts, and installer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]


def _isolated_env(
    tmp_dir: Path,
    *,
    extra: dict[str, str] | None = None,
    include_xdg_data: bool = True,
) -> dict[str, str]:
    home_dir = tmp_dir / "home"
    xdg_config = tmp_dir / "xdg_config"
    xdg_runtime = tmp_dir / "xdg_runtime"
    for d in (home_dir, xdg_config, xdg_runtime):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    for var in ("IBUS_VOICE_MODEL_DIR", "IBUS_VOICE_KEY", "IBUS_VOICE_THREADS"):
        env.pop(var, None)
    env["HOME"] = str(home_dir)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_RUNTIME_DIR"] = str(xdg_runtime)
    if include_xdg_data:
        xdg_data = tmp_dir / "xdg_data"
        xdg_data.mkdir(parents=True, exist_ok=True)
        env["XDG_DATA_HOME"] = str(xdg_data)
    else:
        env.pop("XDG_DATA_HOME", None)
    if extra:
        env.update(extra)
    return env


def _load_gi_ibus():
    try:
        import gi

        gi.require_version("IBus", "1.0")
        from gi.repository import IBus

        IBus.init()
        return IBus
    except Exception as exc:
        raise unittest.SkipTest(f"PyGObject / IBus typelib unavailable: {exc}") from exc


def _create_fake_ibus_daemon(bin_dir: Path, sentinel: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    daemon = bin_dir / "ibus-daemon"
    daemon.write_text(
        f"#!/usr/bin/env bash\necho \"CALLED $*\" >> {str(sentinel)!r}\nexit 1\n",
        encoding="utf-8",
    )
    daemon.chmod(0o755)
    return bin_dir


def _live_component_sha256() -> str | None:
    live_xml = Path.home() / ".local" / "share" / "ibus" / "component" / "voice-tr.xml"
    if not live_xml.is_file():
        return None
    return hashlib.sha256(live_xml.read_bytes()).hexdigest()


class TestIbusXmlModule(unittest.TestCase):
    """Tests for voice_on_linux.ibus_xml rendering, escaping, atomic writes, and validation."""

    def test_import_has_no_log_file_side_effect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = _isolated_env(tmp)
            proc = subprocess.run(
                [sys.executable, "-c", "import voice_on_linux.ibus_xml"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            logs = list((tmp / "xdg_runtime").glob("*.log"))
            self.assertEqual(logs, [], f"Unexpected log files created at import: {logs}")

    def test_render_write_validate_and_special_char_escaping(self) -> None:
        IBus = _load_gi_ibus()
        from voice_on_linux.ibus_xml import (
            render_component_xml,
            validate_component_xml,
            write_component_xml,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            weird_exec = (
                f"{tmp}/türkçe & <özel> \"çift\" 'tek' ğüşıöçİ/run-engine.sh --ibus"
            )
            xml_text = render_component_xml(weird_exec)
            root = ET.fromstring(xml_text)
            self.assertEqual(root.findtext("exec"), weird_exec)
            self.assertIn("&amp;", xml_text)
            self.assertIn("&lt;özel&gt;", xml_text)

            out_xml = tmp / "nested" / "voice-tr.xml"
            written = write_component_xml(out_xml, weird_exec)
            self.assertEqual(written, out_xml)
            self.assertTrue(validate_component_xml(out_xml))

            comp = IBus.Component.new_from_file(str(out_xml))
            self.assertEqual(comp.get_name(), "org.freedesktop.IBus.VoiceTr")
            self.assertEqual(comp.get_exec(), weird_exec)
            engines = comp.get_engines()
            self.assertEqual(len(engines), 1)
            self.assertEqual(engines[0].get_name(), "voice-tr")
            self.assertEqual(engines[0].get_language(), "tr")

    def test_render_rejects_invalid_inputs_and_missing_placeholder(self) -> None:
        from voice_on_linux.ibus_xml import render_component_xml

        with self.assertRaises(ValueError):
            render_component_xml("")
        with self.assertRaises(ValueError):
            render_component_xml("   ")
        with self.assertRaises(ValueError):
            render_component_xml("bad\x00path")

        with tempfile.TemporaryDirectory() as td:
            bad_tpl = Path(td) / "no_placeholder.xml.in"
            bad_tpl.write_text("<component><name>x</name></component>", encoding="utf-8")
            with self.assertRaises(ValueError):
                render_component_xml("/usr/bin/true", template_path=bad_tpl)

    def test_validate_rejects_malformed_and_incomplete_xml(self) -> None:
        from voice_on_linux.ibus_xml import validate_component_xml

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertFalse(validate_component_xml(tmp / "missing.xml"))

            broken = tmp / "broken.xml"
            broken.write_text("<component><unclosed", encoding="utf-8")
            self.assertFalse(validate_component_xml(broken))

            wrong_root = tmp / "wrong_root.xml"
            wrong_root.write_text("<notcomponent><name>x</name></notcomponent>", encoding="utf-8")
            self.assertFalse(validate_component_xml(wrong_root))

            no_engine = tmp / "no_engine.xml"
            no_engine.write_text(
                "<component><name>org.example</name><exec>/bin/true</exec><engines/></component>",
                encoding="utf-8",
            )
            self.assertFalse(validate_component_xml(no_engine))

    def test_cli_write_and_validate_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_xml = tmp / "cli-voice-tr.xml"
            exec_cmd = f"{tmp}/app/run-engine.sh --ibus"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "voice_on_linux.ibus_xml",
                    "--exec-path",
                    exec_cmd,
                    "--output",
                    str(out_xml),
                    "--validate",
                ],
                cwd=str(REPO_ROOT),
                env=_isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_xml.is_file())

            val_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "voice_on_linux.ibus_xml",
                    "--validate",
                    str(out_xml),
                ],
                cwd=str(REPO_ROOT),
                env=_isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(val_proc.returncode, 0, val_proc.stderr)


class TestWrapperScripts(unittest.TestCase):
    """Tests for executable permissions, bash syntax, and symlink safety of shell scripts."""

    def test_all_shell_scripts_executable_and_valid_syntax(self) -> None:
        for name in ("run-engine.sh", "start-ibus.sh", "install.sh", "uninstall.sh"):
            script = REPO_ROOT / name
            self.assertTrue(script.is_file(), f"Missing script: {name}")
            self.assertTrue(os.access(script, os.X_OK), f"Script must be executable: {name}")
            syn = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(syn.returncode, 0, f"{name}: {syn.stderr}")

    def test_symlinked_run_engine_works_from_different_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            link = tmp / "voice-wrapper-link"
            link.symlink_to(REPO_ROOT / "run-engine.sh")
            proc = subprocess.run(
                [str(link), "--help"],
                cwd=str(tmp),
                env=_isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("--ibus", proc.stdout)

    def test_start_ibus_help_does_not_spawn_daemon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = _create_fake_ibus_daemon(tmp / "fake_bin", sentinel)
            env = _isolated_env(
                tmp,
                extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
            )
            proc = subprocess.run(
                [str(REPO_ROOT / "start-ibus.sh"), "--help"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(sentinel.exists())


class TestIsolatedInstallAndUninstall(unittest.TestCase):
    """End-to-end isolated install.sh and uninstall.sh behavior tests."""

    def test_help_and_unknown_flag_exit_codes(self) -> None:
        for script_name in ("install.sh", "uninstall.sh"):
            script = REPO_ROOT / script_name
            hlp = subprocess.run(
                ["bash", str(script), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(hlp.returncode, 0, hlp.stderr)

            bad = subprocess.run(
                ["bash", str(script), "--nonexistent-flag-xyz"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_missing_prereqs_fail_without_creating_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            iso_bin = tmp / "iso_bin"
            iso_bin.mkdir()
            for tool in (
                "bash",
                "sh",
                "dirname",
                "basename",
                "readlink",
                "mkdir",
                "rm",
                "cp",
                "cat",
                "python3",
            ):
                for base in ("/usr/bin", "/bin"):
                    cand = Path(base) / tool
                    if cand.exists() and not (iso_bin / tool).exists():
                        (iso_bin / tool).symlink_to(cand)

            prefix = tmp / "should_not_exist_prefix"
            comp_dir = tmp / "should_not_exist_comp"
            proc = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=_isolated_env(tmp, extra={"PATH": str(iso_bin)}),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(prefix.exists())
            self.assertFalse(comp_dir.exists())

    def test_missing_gi_python_fails_prereq_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = tmp / "fake_bin"
            fake_bin.mkdir()
            fake_py = fake_bin / "python3"
            fake_py.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
            fake_py.chmod(0o755)
            for tool in ("parec", "ibus"):
                p = fake_bin / tool
                p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)

            env = _isolated_env(
                tmp,
                extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
            )
            proc = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(tmp / "p"),
                    "--component-dir",
                    str(tmp / "c"),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("python3-gi", proc.stderr)

    def test_relative_prefix_and_data_home_guards(self) -> None:
        IBus = _load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = _create_fake_ibus_daemon(tmp / "fake_bin", tmp / "ibus_called.log")
            env = _isolated_env(
                tmp,
                include_xdg_data=False,
                extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
            )
            rel_prefix = "rel-prefix"
            inst = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    rel_prefix,
                    "--component-dir",
                    str(tmp / "component"),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)
            comp = IBus.Component.new_from_file(str(tmp / "component" / "voice-tr.xml"))
            self.assertEqual(comp.get_exec(), f"{tmp / rel_prefix}/run-engine.sh --ibus")

            # Uninstaller must refuse the bare XDG data dir even with XDG_DATA_HOME unset.
            data_home = tmp / "home" / ".local" / "share"
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "uninstall.sh"), "--prefix", str(data_home)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_default_xdg_and_home_fallback_install_registry_and_uninstall(self) -> None:
        IBus = _load_gi_ibus()
        before_live = _live_component_sha256()

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = _create_fake_ibus_daemon(tmp / "fake_bin", sentinel)
            env = _isolated_env(
                tmp,
                include_xdg_data=False,
                extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
            )

            inst = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)
            self.assertFalse(sentinel.exists())

            expected_prefix = tmp / "home" / ".local" / "share" / "voice-on-linux"
            expected_comp_dir = tmp / "home" / ".local" / "share" / "ibus" / "component"
            expected_xml = expected_comp_dir / "voice-tr.xml"
            self.assertTrue((expected_prefix / "run-engine.sh").is_file())
            self.assertTrue(expected_xml.is_file())

            comp = IBus.Component.new_from_file(str(expected_xml))
            self.assertEqual(comp.get_exec(), f"{expected_prefix}/run-engine.sh --ibus")

            reg_env = dict(env)
            reg_env["IBUS_COMPONENT_PATH"] = f"{expected_comp_dir}:/usr/share/ibus/component"
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import json, gi; gi.require_version('IBus','1.0'); "
                        "from gi.repository import IBus; "
                        "reg = IBus.Registry.new(); reg.load(); "
                        "comps = [c for c in reg.get_components() if c.get_name() == 'org.freedesktop.IBus.VoiceTr']; "
                        "print(json.dumps({'count': len(comps), 'exec': comps[0].get_exec() if comps else ''}))"
                    ),
                ],
                cwd=str(tmp),
                env=reg_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            info = json.loads(probe.stdout)
            self.assertEqual(info["count"], 1)
            self.assertIn(str(expected_prefix / "run-engine.sh"), info["exec"])

            # Preserve unrelated files in component-dir and HOME
            unrelated_xml = expected_comp_dir / "other.xml"
            unrelated_xml.write_text("<component/>", encoding="utf-8")
            unrelated_home = tmp / "home" / "keep.txt"
            unrelated_home.write_text("safe", encoding="utf-8")

            uninst = subprocess.run(
                ["bash", str(REPO_ROOT / "uninstall.sh")],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst.returncode, 0, uninst.stdout + "\n" + uninst.stderr)
            self.assertFalse(expected_xml.exists())
            self.assertFalse(expected_prefix.exists())
            self.assertTrue(unrelated_xml.is_file())
            self.assertEqual(unrelated_home.read_text(encoding="utf-8"), "safe")
            self.assertFalse(sentinel.exists())

            # Idempotent second run
            uninst2 = subprocess.run(
                ["bash", str(REPO_ROOT / "uninstall.sh")],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst2.returncode, 0, uninst2.stdout + "\n" + uninst2.stderr)

        self.assertEqual(_live_component_sha256(), before_live)

    def test_special_chars_prefix_in_place_install_and_keep_model(self) -> None:
        IBus = _load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = _create_fake_ibus_daemon(tmp / "fake_bin", sentinel)
            env = _isolated_env(
                tmp,
                extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"},
            )

            prefix = tmp / "türkçe & <özel> 'dizin' ğüşıöç"
            comp_dir = tmp / "comp dir & xml"
            inst = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)

            xml_file = comp_dir / "voice-tr.xml"
            comp = IBus.Component.new_from_file(str(xml_file))
            self.assertEqual(comp.get_exec(), f"{prefix}/run-engine.sh --ibus")

            wrapper_help = subprocess.run(
                [str(prefix / "run-engine.sh"), "--help"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(wrapper_help.returncode, 0, wrapper_help.stderr)
            self.assertIn("--ibus", wrapper_help.stdout)

            # Seed a fake model inside default prefix/models/... and verify --keep-model preserves it
            in_prefix_model = prefix / "models" / "qitv-asr-tr-conformer"
            in_prefix_model.mkdir(parents=True, exist_ok=True)
            marker = in_prefix_model / "encoder.int8.onnx"
            marker.write_bytes(b"FAKE_MODEL")

            uninst_keep = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "uninstall.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--keep-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst_keep.returncode, 0, uninst_keep.stdout + "\n" + uninst_keep.stderr)
            self.assertFalse(xml_file.exists())
            self.assertFalse((prefix / "run-engine.sh").exists())
            self.assertTrue(marker.is_file(), "--keep-model must preserve in-prefix model files")

            # Full uninstall without --keep-model removes remaining prefix & model
            uninst_full = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "uninstall.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst_full.returncode, 0, uninst_full.stdout + "\n" + uninst_full.stderr)
            self.assertFalse(prefix.exists())

    def test_in_place_prefix_equals_repo_root(self) -> None:
        IBus = _load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo_copy = tmp / "repo_copy"
            repo_copy.mkdir()
            shutil.copytree(
                REPO_ROOT / "voice_on_linux",
                repo_copy / "voice_on_linux",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copytree(REPO_ROOT / "ibus", repo_copy / "ibus")
            for name in (
                "install.sh",
                "uninstall.sh",
                "run-engine.sh",
                "start-ibus.sh",
                "pyproject.toml",
                "requirements.txt",
                "LICENSE",
                "README.md",
            ):
                shutil.copy2(REPO_ROOT / name, repo_copy / name)

            comp_dir = tmp / "comp"
            proc = subprocess.run(
                [
                    "bash",
                    str(repo_copy / "install.sh"),
                    "--prefix",
                    str(repo_copy),
                    "--component-dir",
                    str(comp_dir),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(repo_copy),
                env=_isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertTrue((repo_copy / "voice_on_linux" / "config.py").is_file())
            comp = IBus.Component.new_from_file(str(comp_dir / "voice-tr.xml"))
            self.assertEqual(comp.get_exec(), f"{repo_copy}/run-engine.sh --ibus")


class TestRealSystemSitePackagesVenv(unittest.TestCase):
    """Tests real `--system-site-packages` `.venv` creation and system GI/numpy inheritance."""

    def test_real_venv_inherits_gi_ibus_and_numpy(self) -> None:
        _load_gi_ibus()
        probe_venv = subprocess.run(
            [sys.executable, "-m", "venv", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe_venv.returncode != 0:
            self.skipTest("python3-venv unavailable")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            prefix = tmp / "venv_prefix"
            comp_dir = tmp / "comp"
            env = _isolated_env(tmp)

            inst = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)

            pyvenv_cfg = (prefix / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8")
            self.assertIn("include-system-site-packages = true", pyvenv_cfg)

            venv_python = prefix / ".venv" / "bin" / "python"
            check = subprocess.run(
                [
                    str(venv_python),
                    "-c",
                    "import gi; gi.require_version('IBus','1.0'); from gi.repository import IBus; import numpy; print('OK')",
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(check.stdout.strip(), "OK")

            wrapper_help = subprocess.run(
                [str(prefix / "run-engine.sh"), "--help"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(wrapper_help.returncode, 0, wrapper_help.stderr)
            self.assertIn("--ibus", wrapper_help.stdout)


if __name__ == "__main__":
    unittest.main()
