"""Unit tests for tools/audit_submission.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import audit_submission as audit  # noqa: E402


def _by_name(results):
    return {f"{r.section}.{r.name}": r for r in results}


def test_current_repo_passes_non_strict():
    res = audit.run_audit(ROOT, docker=False, strict_entry=False)
    by = _by_name(res)
    assert all(r.status != "FAIL" for r in res), [r for r in res if r.status == "FAIL"]
    assert by["manifest.contract"].status == "PASS"
    assert by["manifest.schema_version"].status == "PASS"
    assert by["manifest.starter_entry_point"].status == "WARN"
    assert by["static.forbidden_imports"].status == "PASS"
    assert by["static.third_party_imports"].status == "PASS"
    assert by["static.bundled_assets"].status == "PASS"


def test_strict_entry_flags_starter_policy():
    res = audit.run_audit(ROOT, docker=False, strict_entry=True)
    by = _by_name(res)
    assert by["manifest.starter_entry_point"].status == "FAIL"


def test_manifest_rejects_bad_schema_and_shadowing(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"contract": "v0", "schema_version": 2, "entry_point": "policy.foo:Bar", "port": 9000})
    )
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text("")
    res, _ = audit.audit_manifest(tmp_path)
    by = _by_name(res)
    assert by["manifest.schema_version"].status == "FAIL"
    assert by["manifest.port"].status == "FAIL"
    assert by["manifest.shadowing"].status == "FAIL"


def test_static_detects_forbidden_import_and_online_hazard(tmp_path: Path):
    pdir = tmp_path / "policy"
    pdir.mkdir()
    (pdir / "bad.py").write_text(
        "import rc_engine\n"
        "from pathlib import Path\n"
        "x = Path(__file__).with_name('does_not_exist.json')\n"
        "def load():\n"
        "    return foo(pretrained=True)\n"
    )
    res = audit.audit_policy_static(tmp_path)
    by = _by_name(res)
    assert by["static.forbidden_imports"].status == "FAIL"
    assert by["static.bundled_assets"].status == "FAIL"
    assert by["static.offline_weight_hazards"].status == "WARN"


def test_weights_dir_checks_archives_and_files(tmp_path: Path):
    (tmp_path / "model.safetensors").write_bytes(b"ok")
    (tmp_path / "extra.zip").write_bytes(b"zip")
    res = audit.audit_weights_dir(tmp_path, "policy.example:ExamplePolicy")
    by = _by_name(res)
    assert by["weights.no_archives"].status == "FAIL"
    assert by["weights.example_weights"].status == "PASS"


def test_weights_dir_flags_external_symlinks(tmp_path: Path):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"weights")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "model.safetensors").symlink_to(blob)
    res = audit.audit_weights_dir(snap, "policy.example:ExamplePolicy")
    by = _by_name(res)
    assert by["weights.self_contained"].status == "FAIL"


def test_repo_limits_ignores_gitignored_data(tmp_path: Path):
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("data/\n")
    (tmp_path / "README.md").write_text("hi\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "arm.mjb").write_bytes(b"0" * 1024)
    res = audit.audit_repo_limits(tmp_path)
    by = _by_name(res)
    assert by["repo.forbidden_files"].status == "PASS"
    assert by["repo.file_count"].detail.startswith("2 /")


def test_standalone_program_entry_without_policy_dir(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(json.dumps({"contract": "v0", "entry_point": "serve.py"}))
    (tmp_path / "serve.py").write_text("import json\nprint(json.dumps({}))\n")
    res = audit.run_audit(tmp_path, docker=False)
    assert all(r.status != "FAIL" for r in res), [r for r in res if r.status == "FAIL"]


def test_package_module_entry_scans_dunder_main(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(json.dumps({"contract": "v0", "entry_point": "myserver"}))
    pkg = tmp_path / "myserver"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text("from pathlib import Path\nPath(__file__).with_name('missing.json')\n")
    res = audit.audit_policy_static(tmp_path, entry_point="myserver")
    by = _by_name(res)
    assert by["static.bundled_assets"].status == "FAIL"
