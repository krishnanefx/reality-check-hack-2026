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
    assert "manifest.starter_entry_point" not in by
    assert by["static.forbidden_imports"].status == "PASS"
    assert by["static.third_party_imports"].status == "PASS"
    assert by["static.bundled_assets"].status == "PASS"


def test_strict_entry_flags_starter_policy(tmp_path: Path):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    manifest["entry_point"] = "policy.example:ExamplePolicy"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    relaxed, _ = audit.audit_manifest(tmp_path)
    strict, _ = audit.audit_manifest(tmp_path, strict_entry=True)
    assert _by_name(relaxed)["manifest.starter_entry_point"].status == "WARN"
    assert _by_name(strict)["manifest.starter_entry_point"].status == "FAIL"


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


def test_repo_limits_uses_committed_ref(tmp_path: Path):
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("data/\n")
    (tmp_path / "README.md").write_text("hi\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "committed.mp4").write_bytes(b"video")
    subprocess.run(["git", "add", "-f", ".gitignore", "README.md", ".venv/committed.mp4"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "private-copy.mp4").write_bytes(b"0" * 1024)
    res = audit.audit_repo_limits(tmp_path)
    by = _by_name(res)
    assert by["repo.forbidden_files"].status == "FAIL"
    assert ".venv/committed.mp4" in by["repo.forbidden_files"].detail
    assert "private-copy.mp4" not in by["repo.forbidden_files"].detail
    assert by["repo.file_count"].detail.startswith("3 /")


def test_weights_dir_enforces_size_cap_and_warns_unknown_entry(tmp_path: Path):
    sparse = tmp_path / "huge.bin"
    with open(sparse, "wb") as f:
        f.truncate(108_000_000_000)
    res = audit.audit_weights_dir(tmp_path, "policy.custom:CustomPolicy")
    by = _by_name(res)
    assert by["weights.size_cap"].status == "FAIL"
    assert by["weights.required_files_unchecked"].status == "WARN"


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


def test_docker_ro_smoke_catches_write_beside_file(tmp_path: Path):
    import os
    import shutil

    if shutil.which("docker") is None:
        return
    os.chmod(tmp_path, 0o755)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"contract": "v0", "schema_version": 3, "entry_point": "policy.probe:WritePolicy"})
    )
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "__init__.py").write_text("")
    (tmp_path / "policy" / "probe.py").write_text(
        "from pathlib import Path\n"
        "from rc_sdk.policy import Policy\n"
        "class WritePolicy(Policy):\n"
        "    def load(self):\n"
        "        Path(__file__).with_name('wrote.txt').write_text('boom')\n"
        "    def act(self, obs):\n"
        "        return {'type': 'joint_delta', 'values': [0.0]*6, 'gripper': 0.0}\n"
    )
    weights = tmp_path / "w"
    weights.mkdir()
    os.chmod(weights, 0o755)
    (weights / "dummy.bin").write_bytes(b"ok")
    os.chmod(weights / "dummy.bin", 0o644)
    res = audit.audit_docker_offline(tmp_path, audit.DEFAULT_IMAGE, weights, "policy.probe:WritePolicy", strict_entry=True)
    by = _by_name(res)
    assert by["docker.ro_smoke_test"].status == "FAIL"
    assert "Read-only file system" in by["docker.ro_smoke_test"].detail or "load_failed" in by["docker.ro_smoke_test"].detail

    # Also verify strict_entry=True fails when --weights is omitted for non-starter policy
    res_no_w = audit.audit_docker_offline(tmp_path, audit.DEFAULT_IMAGE, None, "policy.probe:WritePolicy", strict_entry=True)
    by_no_w = _by_name(res_no_w)
    assert by_no_w["docker.ro_smoke_test"].status == "FAIL"


def test_ref_export_audits_committed_tree_and_rejects_bad_ref(tmp_path: Path):
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"contract": "v0", "schema_version": 3, "entry_point": "policy.example:ExamplePolicy"})
    )
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "__init__.py").write_text("")
    (tmp_path / "policy" / "example.py").write_text("class ExamplePolicy: pass\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "starter"], cwd=tmp_path, check=True)

    # Mutate working tree to a non-starter policy without committing
    (tmp_path / "manifest.json").write_text(
        json.dumps({"contract": "v0", "schema_version": 3, "entry_point": "policy.probe:Probe"})
    )
    (tmp_path / "policy" / "probe.py").write_text("class Probe: pass\n")

    # Auditing HEAD in strict mode must still see committed ExamplePolicy and FAIL
    res = audit.run_audit(tmp_path, docker=False, strict_entry=True)
    by = _by_name(res)
    assert by["manifest.starter_entry_point"].status == "FAIL"
    assert by["repo.working_tree_dirty"].status == "WARN"

    # Invalid --ref must FAIL instead of falling back to working copy
    bad = audit.run_audit(tmp_path, docker=False, ref="no-such-ref")
    assert _by_name(bad)["repo.git_ref"].status == "FAIL"

    # Resolved ref must be pinned to an immutable 40-char SHA
    pinned, err = audit._resolve_git_ref(tmp_path, "HEAD")
    assert err is None and pinned is not None and len(pinned) == 40


def test_staging_excludes_dotenv_and_weights(tmp_path: Path):
    import shutil

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "run.sh").chmod(0o755)
    (tmp_path / "target.txt").write_text("hello")
    (tmp_path / "alias.txt").symlink_to("target.txt")
    (tmp_path / ".env").write_text("SECRET=123\n")
    w = tmp_path / "weights"
    w.mkdir()
    (w / "big.bin").write_bytes(b"weights")
    staged = audit._stage_submission_host(tmp_path, exclude_dir=w)
    try:
        assert (staged / "manifest.json").is_file()
        assert (staged / "run.sh").stat().st_mode & 0o111
        assert (staged / "alias.txt").read_text() == "hello"
        assert not (staged / ".env").exists()
        assert not (staged / "weights" / "big.bin").exists()
    finally:
        shutil.rmtree(staged.parent, ignore_errors=True)

    # Broken symlink must fail staging instead of being silently dropped
    (tmp_path / "broken.py").symlink_to("does_not_exist.py")
    try:
        audit._stage_submission_host(tmp_path, exclude_dir=w)
        raise AssertionError("expected ValueError for broken symlink")
    except ValueError as exc:
        assert "broken, cyclic, or escaping symlink" in str(exc)
    (tmp_path / "broken.py").unlink()

    # Cyclic symlink must fail cleanly with ValueError (not RuntimeError)
    (tmp_path / "loop_a.py").symlink_to("loop_b.py")
    (tmp_path / "loop_b.py").symlink_to("loop_a.py")
    try:
        audit._stage_submission_host(tmp_path, exclude_dir=w)
        raise AssertionError("expected ValueError for cyclic symlink")
    except ValueError as exc:
        assert "broken, cyclic, or escaping symlink" in str(exc)
    (tmp_path / "loop_a.py").unlink()
    (tmp_path / "loop_b.py").unlink()

    # Symlink targeting excluded directory (scripts/) must fail staging
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "helper.py").write_text("x = 1\n")
    (tmp_path / "escape_excl.py").symlink_to("scripts/helper.py")
    try:
        audit._stage_submission_host(tmp_path, exclude_dir=w)
        raise AssertionError("expected ValueError for excluded-dir symlink")
    except ValueError as exc:
        assert "targets excluded path" in str(exc)
    (tmp_path / "escape_excl.py").unlink()

    # Escaping directory symlink must fail staging
    (tmp_path / "ext_dir").symlink_to("/tmp")
    try:
        audit._stage_submission_host(tmp_path, exclude_dir=w)
        raise AssertionError("expected ValueError for escaping dir symlink")
    except ValueError as exc:
        assert "broken, cyclic, or escaping symlink" in str(exc)


def test_docker_smoke_rejects_malformed_action(tmp_path: Path):
    import os
    import shutil

    if shutil.which("docker") is None:
        return
    os.chmod(tmp_path, 0o755)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"contract": "v0", "schema_version": 3, "entry_point": "policy.bad:BadActionPolicy"})
    )
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "__init__.py").write_text("")
    (tmp_path / "policy" / "bad.py").write_text(
        "from rc_sdk.policy import Policy\n"
        "class BadActionPolicy(Policy):\n"
        "    def load(self): pass\n"
        "    def act(self, obs): return {'type': 'joint_delta'}\n"
    )
    w = tmp_path / "w"
    w.mkdir()
    os.chmod(w, 0o755)
    (w / "dummy.bin").write_bytes(b"ok")
    os.chmod(w / "dummy.bin", 0o644)
    res = audit.audit_docker_offline(tmp_path, audit.DEFAULT_IMAGE, w, "policy.bad:BadActionPolicy", strict_entry=True)
    by = _by_name(res)
    assert by["docker.ro_smoke_test"].status == "FAIL"
    assert "expected six joint deltas" in by["docker.ro_smoke_test"].detail
