"""Pre-submission audit for the Reality Check judged image (`rc-policy-v13`).

Checks everything that can fail a judged submission and burn a 60-minute cooldown:
  1. Repository limits & hygiene (<=200 MB, <=2000 files, <=20 MB/file, no committed weights/secrets/videos).
  2. manifest.json schema, entry_point grammar, dummy-entry warning, and reserved-module shadowing.
  3. Static AST scan of policy/*.py: imports vs rc-policy-v13 image packages, forbidden simulator/dev imports,
     network imports, offline weight-loading hazards, and bundled data files.
  4. Optional --weights DIR layout check (no archives, expected files present).
  5. Optional --docker offline run inside the pinned judged image (--network none, :ro mounts):
     rc_runtime --selfcheck, isolated import of every policy/* module, and selftest.py.

Usage:
    python3 tools/audit_submission.py
    python3 tools/audit_submission.py --weights /path/to/weights
    python3 tools/audit_submission.py --docker
    python3 tools/audit_submission.py --docker --strict-entry --json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_IMAGE = (
    "ghcr.io/lucasucal/rc-policy@"
    "sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99"
)

MAX_REPO_BYTES = 200_000_000  # 200 MB per CHALLENGE.md
MAX_FILE_BYTES = 20_000_000  # 20 MB per CHALLENGE.md
MAX_WEIGHTS_BYTES = 107_400_000_000  # 107.4 GB per CHALLENGE.md
MAX_REPO_FILES = 2000

ENTRY_POINT_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
PATH_PART_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")

FORBIDDEN_EXTS = {
    ".safetensors", ".pt", ".pth", ".ckpt", ".mjb", ".onnx", ".mp4", ".mov", ".avi", ".key",
}
FORBIDDEN_NAMES = {".env"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}

# Verified present in ghcr.io/lucasucal/rc-policy@sha256:2f1c2229... (rc-policy-v13)
IMAGE_PACKAGES = frozenset({
    "rc_sdk", "rc_runtime",
    "torch", "torchvision", "torchaudio", "timm", "cv2", "scipy", "mujoco",
    "safetensors", "PIL", "numpy", "transformers", "lerobot", "accelerate",
    "huggingface_hub", "ultralytics", "onnxruntime", "albumentations",
    "einops", "sklearn", "fastapi", "uvicorn", "yaml", "packaging",
    "pydantic", "starlette", "httpx", "requests", "tqdm", "matplotlib",
})
FORBIDDEN_POLICY_IMPORTS = frozenset({
    "rc_engine", "rc_runner", "tools", "expert", "scripts", "tests", "examples",
})
NETWORK_MODULES = frozenset({
    "urllib", "requests", "httpx", "aiohttp", "http", "socket", "ftplib",
})
ALWAYS_RESERVED = frozenset({"rc_sdk", "rc_runtime"})
STAGING_IGNORED = frozenset({
    "rc_sdk", "Dockerfile", "Dockerfile.legacy", ".git", ".venv", "__pycache__", "scripts", "examples",
})


@dataclass
class CheckResult:
    section: str
    status: str  # PASS | WARN | FAIL
    name: str
    detail: str


def _entry_kind(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("entry_point must be a non-empty string")
    if ":" in value:
        if ENTRY_POINT_RE.fullmatch(value):
            return "class"
        raise ValueError('class entry_point must look like "package.module:Attr"')
    if "/" in value or value.endswith(".py") or "\\" in value:
        if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
            raise ValueError("absolute paths are not allowed")
        parts = value.split("/")
        if "\\" in value or any(p in ("", ".", "..") for p in parts) or not all(PATH_PART_RE.match(p) for p in parts):
            raise ValueError("program path must stay inside the repository")
        if not value.endswith(".py"):
            raise ValueError("program path must end in .py")
        return "file"
    if MODULE_RE.fullmatch(value):
        return "module"
    raise ValueError("entry_point must be 'package.module:Attr', a dotted module path, or a relative .py path")


def _resolve_git_ref(repo: Path, ref: str | None) -> tuple[str | None, str | None]:
    """Resolve `ref` in `repo`.
    Returns `(resolved_ref, error)`:
    - `(None, None)` if `repo` is not a git repo (or has no commits and `ref` was omitted/default).
    - `(ref, None)` if `ref` resolves to a valid git tree.
    - `(None, err)` if `ref` cannot be resolved in a git repo (must FAIL, never silently fall back).
    """
    if not (repo / ".git").exists():
        if ref is not None:
            return None, f"--ref {ref!r} specified, but {repo} is not a git repository"
        return None, None
    target = ref if ref is not None else "HEAD"
    verify = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), "rev-parse", "--verify", f"{target}^{{tree}}"],
        capture_output=True,
        text=True,
    )
    if verify.returncode == 0:
        return verify.stdout.strip(), None
    if ref is None:
        # Unborn HEAD (fresh `git init` with no commits yet) -> audit working tree
        has_commits = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
        )
        if has_commits.returncode != 0:
            return None, None
    return None, f"git ref {target!r} could not be resolved in {repo}"


def _export_git_ref(repo: Path, ref: str) -> Path:
    """Export raw committed blobs at `ref` via `ls-tree` + `cat-file --batch` (zero filters or .gitattributes)."""
    out_dir = Path(tempfile.mkdtemp(prefix="rc-audit-ref-"))
    try:
        ls = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), "ls-tree", "-r", "-z", ref],
            capture_output=True,
            check=True,
        )
        items: list[tuple[str, str, str]] = []
        for raw in ls.stdout.split(b"\0"):
            if not raw:
                continue
            meta, _, path_b = raw.partition(b"\t")
            parts = meta.decode("ascii", errors="replace").split()
            if len(parts) < 3 or parts[1] != "blob":
                continue
            items.append((parts[0], parts[2], path_b.decode("utf-8", errors="surrogateescape")))

        symlinks: list[Path] = []
        if items:
            cat = subprocess.Popen(
                ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "--batch"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            assert cat.stdin is not None and cat.stdout is not None
            try:
                for mode, sha, rel in items:
                    cat.stdin.write(f"{sha}\n".encode("ascii"))
                    cat.stdin.flush()
                    header = cat.stdout.readline().decode("ascii", errors="replace").strip()
                    hparts = header.split()
                    if len(hparts) < 3 or hparts[1] != "blob":
                        raise ValueError(f"unexpected git cat-file header for {rel}: {header}")
                    size = int(hparts[2])
                    data = cat.stdout.read(size)
                    cat.stdout.read(1)  # trailing LF
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if mode == "120000":
                        dest.symlink_to(data.decode("utf-8", errors="surrogateescape"))
                        symlinks.append(dest)
                    else:
                        dest.write_bytes(data)
                        if mode == "100755":
                            os.chmod(dest, 0o755)
            finally:
                cat.stdin.close()
                cat.stdout.close()
                cat.wait()

        base = out_dir.resolve()
        for s in symlinks:
            try:
                s.resolve(strict=True).relative_to(base)
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"broken, cyclic, or escaping symlink in committed ref: {s.relative_to(out_dir)}") from exc
        return out_dir
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise


def _iter_repo_entries(repo: Path, ref: str | None = None) -> tuple[list[tuple[str, int]], str]:
    """Return [(rel_path, size_bytes), ...] for the submitted git ref (or working tree if not a git repo)."""
    resolved, err = _resolve_git_ref(repo, ref)
    if err is not None:
        raise ValueError(err)
    if resolved is not None:
        proc = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), "ls-tree", "-r", "-l", "-z", resolved],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"git ls-tree failed for {resolved!r}")
        entries: list[tuple[str, int]] = []
        for raw in proc.stdout.split(b"\0"):
            if not raw:
                continue
            meta, _, path_b = raw.partition(b"\t")
            parts = meta.decode("ascii", errors="replace").split()
            if len(parts) < 4 or parts[1] != "blob" or parts[0] == "120000":
                continue
            size = int(parts[3]) if parts[3].isdigit() else 0
            entries.append((path_b.decode("utf-8", errors="surrogateescape"), size))
        return entries, f"git:{resolved}"
    entries = []
    for root, dirs, filenames in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__")]
        for fn in filenames:
            if fn == ".git":
                continue
            p = Path(root) / fn
            if p.is_file() and not p.is_symlink():
                entries.append((str(p.relative_to(repo)), p.stat().st_size))
    return entries, "worktree"


def audit_repo_limits(repo: Path, ref: str | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        entries, source = _iter_repo_entries(repo, ref=ref)
    except ValueError as exc:
        return [CheckResult("repo", "FAIL", "git_ref", str(exc))]

    total_bytes = sum(sz for _, sz in entries)
    largest = max(entries, key=lambda item: item[1]) if entries else None
    largest_bytes = largest[1] if largest else 0

    status_count = "FAIL" if len(entries) > MAX_REPO_FILES else "PASS"
    results.append(CheckResult("repo", status_count, "file_count", f"{len(entries)} / {MAX_REPO_FILES} files ({source})"))

    status_size = "FAIL" if total_bytes > MAX_REPO_BYTES else "PASS"
    results.append(
        CheckResult("repo", status_size, "repo_size", f"{total_bytes / 1_000_000:.2f} MB / 200 MB ({source})")
    )

    status_max = "FAIL" if largest_bytes > MAX_FILE_BYTES else "PASS"
    largest_rel = largest[0] if largest else "(none)"
    results.append(
        CheckResult(
            "repo", status_max, "max_file_size",
            f"{largest_bytes / 1_000_000:.2f} MB / 20 MB ({largest_rel})",
        )
    )

    bad_files = []
    for rel, _ in entries:
        p = Path(rel)
        if p.name in FORBIDDEN_NAMES or p.name.startswith(".env.") or p.suffix.lower() in FORBIDDEN_EXTS:
            bad_files.append(rel)
    if bad_files:
        results.append(CheckResult("repo", "FAIL", "forbidden_files", f"found: {', '.join(sorted(bad_files)[:10])}"))
    else:
        results.append(CheckResult("repo", "PASS", "forbidden_files", f"no weights, secrets, or videos in {source}"))

    if source.startswith("git:"):
        st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
        if st.returncode == 0 and st.stdout.strip():
            n_dirty = len(st.stdout.strip().splitlines())
            ref_label = source.split(":", 1)[1]
            results.append(
                CheckResult(
                    "repo",
                    "WARN",
                    "working_tree_dirty",
                    f"{n_dirty} uncommitted/untracked path(s) differ from {ref_label}; all checks ran on committed {ref_label}",
                )
            )
    return results


def audit_manifest(repo: Path, strict_entry: bool = False) -> tuple[list[CheckResult], dict | None]:
    results: list[CheckResult] = []
    mpath = repo / "manifest.json"
    if not mpath.is_file():
        return [CheckResult("manifest", "FAIL", "exists", "manifest.json missing at repo root")], None
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [CheckResult("manifest", "FAIL", "parse", f"invalid JSON: {exc}")], None

    if not isinstance(manifest, dict):
        return [CheckResult("manifest", "FAIL", "schema", "manifest must be a JSON object")], None

    if manifest.get("contract") != "v0":
        results.append(CheckResult("manifest", "FAIL", "contract", f"expected 'v0', got {manifest.get('contract')!r}"))
    else:
        results.append(CheckResult("manifest", "PASS", "contract", "contract='v0'"))

    entry = manifest.get("entry_point")
    try:
        kind = _entry_kind(entry)
        results.append(CheckResult("manifest", "PASS", "entry_point_syntax", f"{entry!r} ({kind})"))
    except ValueError as exc:
        results.append(CheckResult("manifest", "FAIL", "entry_point_syntax", str(exc)))
        kind = None

    if kind == "class":
        sv = manifest.get("schema_version")
        if type(sv) is not int or sv != 3:
            results.append(CheckResult("manifest", "FAIL", "schema_version", f"expected int 3, got {sv!r}"))
        else:
            results.append(CheckResult("manifest", "PASS", "schema_version", "schema_version=3"))

    if "port" in manifest and (type(manifest["port"]) is not int or manifest["port"] != 8080):
        results.append(CheckResult("manifest", "FAIL", "port", f"port must be 8080 or omitted, got {manifest['port']!r}"))
    else:
        results.append(CheckResult("manifest", "PASS", "port", f"port={manifest.get('port', 8080)}"))

    if "weights" in manifest and manifest["weights"] is not None and not isinstance(manifest["weights"], dict):
        results.append(CheckResult("manifest", "FAIL", "weights_field", "weights must be an object or omitted"))

    if entry == "policy.example:ExamplePolicy":
        results.append(
            CheckResult(
                "manifest",
                "FAIL" if strict_entry else "WARN",
                "starter_entry_point",
                "still points to starter dummy policy.example:ExamplePolicy (scores 0)",
            )
        )

    # Shadowing check for top-level importable packages/modules not stripped by staging
    shadowed = []
    for p in sorted(repo.iterdir()):
        if p.name.startswith(".") or p.name in STAGING_IGNORED:
            continue
        is_pkg = p.is_dir() and (p / "__init__.py").is_file()
        is_mod = p.is_file() and p.suffix == ".py"
        if not (is_pkg or is_mod):
            continue
        name = p.stem if is_mod else p.name
        if name in ALWAYS_RESERVED or name in IMAGE_PACKAGES or name in sys.stdlib_module_names:
            shadowed.append(name)
    if shadowed:
        results.append(CheckResult("manifest", "FAIL", "shadowing", f"top-level packages shadow image/stdlib: {shadowed}"))
    else:
        results.append(CheckResult("manifest", "PASS", "shadowing", "no importable top-level package shadows image/stdlib"))

    return results, manifest


def _collect_ast_files(repo: Path, entry_point: str | None = None) -> dict[str, ast.Module]:
    trees: dict[str, ast.Module] = {}
    policy_dir = repo / "policy"
    if policy_dir.is_dir():
        for p in sorted(policy_dir.rglob("*.py")):
            rel = str(p.relative_to(repo))
            trees[rel] = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
    if entry_point:
        try:
            kind = _entry_kind(entry_point)
        except ValueError:
            kind = None
        if kind == "file":
            ep_file = repo / entry_point
            if ep_file.is_file():
                rel = str(ep_file.relative_to(repo))
                trees.setdefault(rel, ast.parse(ep_file.read_text(encoding="utf-8"), filename=rel))
        elif kind == "module":
            mod_rel = Path(*entry_point.split("."))
            mod_file = repo / f"{mod_rel}.py"
            mod_dir = repo / mod_rel
            if mod_file.is_file():
                rel = str(mod_file.relative_to(repo))
                trees.setdefault(rel, ast.parse(mod_file.read_text(encoding="utf-8"), filename=rel))
            elif mod_dir.is_dir():
                for cand in sorted(mod_dir.rglob("*.py")):
                    rel = str(cand.relative_to(repo))
                    trees.setdefault(rel, ast.parse(cand.read_text(encoding="utf-8"), filename=rel))
    return trees


def audit_policy_static(repo: Path, entry_point: str | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []
    trees = _collect_ast_files(repo, entry_point=entry_point)
    if not trees:
        return [CheckResult("static", "FAIL", "policy_dir", "no policy/ package or program entry_point Python files found")]
    stdlib = sys.stdlib_module_names
    forbidden_hits: list[str] = []
    unknown_pkgs: dict[str, list[str]] = {}
    network_hits: list[str] = []
    missing_assets: list[str] = []
    offline_hazards: list[str] = []

    for rel, tree in trees.items():
        # Collect imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    _classify_import(rel, top, stdlib, forbidden_hits, unknown_pkgs, network_hits)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue  # relative import within policy/
                if node.module:
                    top = node.module.split(".", 1)[0]
                    _classify_import(rel, top, stdlib, forbidden_hits, unknown_pkgs, network_hits)

            # Check Path(__file__).with_name("...") references
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "with_name":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    asset = (repo / rel).parent / node.args[0].value
                    if not asset.exists():
                        missing_assets.append(f"{rel} -> {node.args[0].value}")

            # Check pretrained=True / weights="DEFAULT" / from_pretrained without offline guard
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "pretrained" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        offline_hazards.append(f"{rel}:{node.lineno} pretrained=True")
                    if kw.arg in ("weights", "weights_backbone") and isinstance(kw.value, ast.Constant):
                        if isinstance(kw.value.value, str) and kw.value.value.upper() == "DEFAULT":
                            offline_hazards.append(f"{rel}:{node.lineno} {kw.arg}='DEFAULT'")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                    has_local = any(
                        kw.arg == "local_files_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_local:
                        offline_hazards.append(f"{rel}:{node.lineno} from_pretrained() without local_files_only=True")

    if forbidden_hits:
        results.append(CheckResult("static", "FAIL", "forbidden_imports", "; ".join(sorted(set(forbidden_hits)))))
    else:
        results.append(CheckResult("static", "PASS", "forbidden_imports", f"0 forbidden imports across {len(trees)} files"))

    if unknown_pkgs:
        detail = "; ".join(f"{pkg} ({', '.join(sorted(set(files)))})" for pkg, files in sorted(unknown_pkgs.items()))
        results.append(CheckResult("static", "WARN", "third_party_imports", f"not in verified rc-policy-v13 list: {detail}"))
    else:
        results.append(CheckResult("static", "PASS", "third_party_imports", "all third-party imports are in rc-policy-v13"))

    if network_hits:
        results.append(
            CheckResult("static", "WARN", "network_imports", f"network modules imported (must not run in judging): {', '.join(sorted(set(network_hits)))}")
        )
    else:
        results.append(CheckResult("static", "PASS", "network_imports", "no network modules imported in policy/"))

    if missing_assets:
        results.append(CheckResult("static", "FAIL", "bundled_assets", f"missing: {', '.join(missing_assets)}"))
    else:
        results.append(CheckResult("static", "PASS", "bundled_assets", "all Path(__file__).with_name() assets exist"))

    if offline_hazards:
        results.append(CheckResult("static", "WARN", "offline_weight_hazards", "; ".join(offline_hazards)))
    else:
        results.append(CheckResult("static", "PASS", "offline_weight_hazards", "no unguarded online weight downloads detected"))

    # Check if ExpertPolicy still requires RC_ORACLE_URL
    ep_path = repo / "policy" / "expert_policy.py"
    if ep_path.is_file():
        ep_text = ep_path.read_text(encoding="utf-8")
        if "no scene source: set RC_ORACLE_URL" in ep_text:
            results.append(
                CheckResult(
                    "static", "WARN", "expert_policy_oracle_only",
                    "policy/expert_policy.py still requires RC_ORACLE_URL in load() (cannot run in judged image yet)",
                )
            )
    return results


def _classify_import(
    rel: str,
    top: str,
    stdlib: frozenset[str],
    forbidden_hits: list[str],
    unknown_pkgs: dict[str, list[str]],
    network_hits: list[str],
) -> None:
    if top == "policy":
        return
    if top in FORBIDDEN_POLICY_IMPORTS:
        forbidden_hits.append(f"{rel} imports {top}")
    if top in NETWORK_MODULES:
        network_hits.append(f"{rel}:{top}")
    if top not in stdlib and top not in IMAGE_PACKAGES and top not in FORBIDDEN_POLICY_IMPORTS:
        unknown_pkgs.setdefault(top, []).append(rel)


def _external_symlinks(root: Path) -> list[str]:
    """Return relative paths of symlinks under `root` whose resolved target lies outside `root`."""
    base = root.resolve()
    bad: list[str] = []
    for p in root.rglob("*"):
        if p.is_symlink():
            try:
                p.resolve().relative_to(base)
            except ValueError:
                bad.append(str(p.relative_to(root)))
    return sorted(bad)


def audit_weights_dir(weights: Path, entry_point: str | None) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not weights.is_dir():
        return [CheckResult("weights", "FAIL", "exists", f"{weights} is not a directory")]
    files = [p for p in weights.rglob("*") if p.is_file()]
    if not files:
        return [CheckResult("weights", "FAIL", "non_empty", f"{weights} is empty")]

    ext_links = _external_symlinks(weights)
    if ext_links:
        results.append(
            CheckResult(
                "weights",
                "FAIL",
                "self_contained",
                f"symlinks point outside weights dir (breaks Docker /weights mount, e.g. HF cache snapshots): "
                f"{', '.join(ext_links[:5])}; use `hf download --local-dir` or `cp -rL`",
            )
        )
    else:
        results.append(CheckResult("weights", "PASS", "self_contained", "no symlinks pointing outside weights dir"))

    total_bytes = sum(p.stat().st_size for p in files)
    status_cap = "FAIL" if total_bytes > MAX_WEIGHTS_BYTES else "PASS"
    results.append(
        CheckResult(
            "weights",
            status_cap,
            "size_cap",
            f"{total_bytes / 1_000_000_000:.3f} GB / 107.4 GB",
        )
    )

    archives = [str(p.relative_to(weights)) for p in files if p.suffix.lower() in ARCHIVE_EXTS]
    if archives:
        results.append(CheckResult("weights", "FAIL", "no_archives", f"archives forbidden in /weights: {archives[:5]}"))
    else:
        results.append(CheckResult("weights", "PASS", "no_archives", f"{len(files)} files, no archives"))

    if entry_point == "policy.example:ExamplePolicy":
        ok = (weights / "model.safetensors").is_file()
        results.append(CheckResult("weights", "PASS" if ok else "FAIL", "example_weights", "model.safetensors present" if ok else "model.safetensors missing"))
    elif entry_point and "expert_policy" in entry_point:
        ok = (weights / "arm" / "arm.mjb").is_file()
        results.append(CheckResult("weights", "PASS" if ok else "FAIL", "arm_mjb", "arm/arm.mjb present" if ok else "arm/arm.mjb missing"))
    else:
        results.append(
            CheckResult(
                "weights",
                "WARN",
                "required_files_unchecked",
                f"required weight layout for {entry_point!r} is not statically known; verify with --docker --weights DIR",
            )
        )
    return results


def _write_example_safetensors(directory: Path) -> Path:
    """Write zero-valued weight [7, 6] + bias [7] safetensors without executing audited repo code."""
    tensors = [("bias", [7], [0.0] * 7), ("weight", [7, 6], [0.0] * 42)]
    header, blob = {}, b""
    for name, shape, values in tensors:
        data = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    path = directory / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)
    return path


def _stage_submission_host(repo: Path, exclude_dir: Path | None = None) -> Path:
    """Stage submission on host excluding STAGING_IGNORED, gitignored files, secrets, and weights.
    Raises ValueError if a tracked/staged symlink is broken or escapes the repository.
    """
    staged = Path(tempfile.mkdtemp(prefix="rc-audit-sub-"))
    dest = staged / "submission"
    dest.mkdir()
    excl_resolved = exclude_dir.resolve() if exclude_dir is not None else None
    try:
        rel_files: list[Path] = []
        if (repo / ".git").exists():
            proc = subprocess.run(
                ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                capture_output=True,
            )
            if proc.returncode == 0:
                for raw in proc.stdout.split(b"\0"):
                    if raw:
                        rel_files.append(Path(raw.decode("utf-8", errors="surrogateescape")))
        if not rel_files:
            for root, dirs, filenames in os.walk(repo):
                kept_dirs: list[str] = []
                for d in dirs:
                    if d in STAGING_IGNORED:
                        continue
                    dp = Path(root) / d
                    if excl_resolved is not None:
                        try:
                            dp.resolve().relative_to(excl_resolved)
                            continue
                        except (OSError, ValueError, RuntimeError):
                            pass
                    if dp.is_symlink():
                        rel_files.append(dp.relative_to(repo))
                    else:
                        kept_dirs.append(d)
                dirs[:] = kept_dirs
                for fn in filenames:
                    p = Path(root) / fn
                    rel_files.append(p.relative_to(repo))

        repo_resolved = repo.resolve()
        for rel in rel_files:
            if not rel.parts or rel.parts[0] in STAGING_IGNORED:
                continue
            if rel.name in FORBIDDEN_NAMES or rel.name.startswith(".env."):
                continue
            src = repo / rel
            if src.is_symlink():
                try:
                    resolved_target = src.resolve(strict=True)
                    resolved_rel = resolved_target.relative_to(repo_resolved)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"broken, cyclic, or escaping symlink in submission: {rel} ({exc})") from exc
                if resolved_rel.parts and resolved_rel.parts[0] in STAGING_IGNORED:
                    raise ValueError(f"symlink in submission targets excluded path: {rel} -> {resolved_rel}")
                if not resolved_target.is_file():
                    raise ValueError(f"symlink in submission does not resolve to a regular file: {rel}")
                if resolved_target.name in FORBIDDEN_NAMES or resolved_target.name.startswith(".env."):
                    continue
                copy_src = resolved_target
            elif src.is_file():
                copy_src = src
            else:
                continue
            if excl_resolved is not None:
                try:
                    copy_src.resolve().relative_to(excl_resolved)
                    continue
                except ValueError:
                    pass
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(copy_src, target)

        os.chmod(staged, 0o755)
        for root, dirs, files in os.walk(dest):
            os.chmod(root, 0o755)
            for fn in files:
                p = Path(root) / fn
                os.chmod(p, 0o755 if (p.stat().st_mode & 0o111) else 0o644)
        return dest
    except Exception:
        shutil.rmtree(staged, ignore_errors=True)
        raise


_RO_SMOKE_HARNESS = r"""
import base64, json, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

port = 18080
cmd = [sys.executable, "-I", "-m", "rc_runtime", "--submission", "/submission", "--port", str(port)]
env = dict(os.environ)
env.update(RC_WEIGHTS_DIR="/weights", RC_SCRATCH="/scratch", RC_POLICY_PORT=str(port), PYTHONUNBUFFERED="1")
proc = subprocess.Popen(cmd, cwd="/submission", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def req(method, path, body=None):
    r = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), dict(e.headers)

def make_jpeg_b64(name):
    sample_p = Path("/sample_obs") / f"{name}.jpg"
    if sample_p.is_file():
        return base64.b64encode(sample_p.read_bytes()).decode()
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (0, 0, 0)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()

def _check_num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) == float("inf"):
        raise ValueError(f"expected finite number, got {v!r}")
    return float(v)

def validate_action(action):
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    if action.get("type") == "action_chunk":
        if "values" in action or "gripper" in action:
            raise ValueError("both joint_delta and action_chunk fields")
        actions = action.get("actions")
        if not isinstance(actions, list) or not 1 <= len(actions) <= 16:
            raise ValueError("chunk must contain 1 to 16 actions")
        if "chunk_len" in action and (type(action["chunk_len"]) is not int or action["chunk_len"] != len(actions)):
            raise ValueError("chunk_len does not match actions")
    else:
        if "actions" in action or "chunk_len" in action:
            raise ValueError("both joint_delta and action_chunk fields")
        actions = [action]
    for item in actions:
        if not isinstance(item, dict) or item.get("type") != "joint_delta":
            raise ValueError("expected joint_delta")
        if any(k not in ("type", "values", "gripper") for k in item):
            raise ValueError("unknown action field")
        vals = item.get("values")
        if not isinstance(vals, list) or len(vals) != 6:
            raise ValueError("expected six joint deltas")
        for v in vals:
            _check_num(v)
        _check_num(item.get("gripper"))

try:
    deadline = time.monotonic() + 60
    last_health = None
    while True:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise SystemExit(f"server exited early ({proc.returncode}): {out[-600:]}")
        try:
            st, body, _ = req("GET", "/healthz")
            last_health = (st, body)
            if st == 200 and body == {}:
                break
        except OSError as exc:
            last_health = str(exc)
        if time.monotonic() > deadline:
            raise SystemExit(f"timeout waiting for /healthz 200 {{}}: last={last_health}")
        time.sleep(0.1)

    while True:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise SystemExit(f"server exited during load ({proc.returncode}): {out[-600:]}")
        try:
            st, body, _ = req("GET", "/readyz")
        except OSError as exc:
            if time.monotonic() > deadline:
                raise SystemExit(f"timeout waiting for /readyz: {exc}")
            time.sleep(0.1)
            continue
        if body.get("ready"):
            if st != 200 or body.get("contract") != "v0" or body.get("schema_version") != 3:
                raise SystemExit(f"/readyz contract mismatch: HTTP {st} {body}")
            break
        if body.get("error"):
            proc.terminate()
            try:
                out, _ = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
            err_lines = [ln.strip() for ln in out.splitlines() if any(k in ln for k in ("Error:", "Exception:", "Errno"))]
            cause = err_lines[-1] if err_lines else (out.strip().splitlines()[-1] if out.strip() else "")
            raise SystemExit(f"/readyz failed ({body.get('error_code')}): {body.get('error')} | {cause[:250]}")
        if time.monotonic() > deadline:
            raise SystemExit(f"timeout waiting for /readyz: {body}")
        time.sleep(0.1)

    views = ("wrist", "left", "right")
    obs = {
        "schema_version": 3,
        "episode_id": "ro-audit-ep",
        "step": 0,
        "task_id": "bolt_to_tray",
        "instruction": "Move the bolt to the tray.",
        "images": {v: make_jpeg_b64(v) for v in views},
        "goal": {v: make_jpeg_b64(f"goal-{v}") for v in views},
        "proprio": {
            "joint_pos": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0],
            "joint_vel": [0.0] * 6,
            "gripper": 0.9968,
            "ee_pos": [0.5254, -0.0664, 0.3974],
            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422],
        },
    }
    st, body, headers = req("POST", "/act", obs)
    if st != 200:
        raise SystemExit(f"/act returned HTTP {st}: {body}")
    if body.get("episode_id") != "ro-audit-ep" or type(body.get("step")) is not int or body.get("step") != 0:
        raise SystemExit(f"/act bad echo: {body}")
    low = {k.lower(): v for k, v in headers.items()}
    if low.get("x-rc-episode-id") != "ro-audit-ep" or low.get("x-rc-step") != "0":
        raise SystemExit(f"/act missing/bad echo headers: {headers}")
    try:
        validate_action(body.get("action"))
    except ValueError as exc:
        raise SystemExit(f"/act rejected action ({exc}): {json.dumps(body.get('action'))[:250]}")
    print("RO_SMOKE_PASS")
finally:
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
"""


def audit_docker_offline(
    repo: Path,
    image: str,
    weights: Path | None,
    entry_point: str | None,
    strict_entry: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    if shutil.which("docker") is None:
        return [CheckResult("docker", "FAIL", "docker_cli", "docker not found in PATH")]

    temp_weights: Path | None = None
    staged_sub: Path | None = None
    try:
        try:
            staged_sub = _stage_submission_host(repo, exclude_dir=weights)
        except ValueError as exc:
            return [CheckResult("docker", "FAIL", "stage_submission", str(exc))]
        if weights is None and entry_point == "policy.example:ExamplePolicy":
            temp_weights = Path(tempfile.mkdtemp(prefix="rc-audit-weights-"))
            _write_example_safetensors(temp_weights)
            os.chmod(temp_weights, 0o755)
            for p in temp_weights.rglob("*"):
                os.chmod(p, 0o644 if p.is_file() else 0o755)
            weights_mount = temp_weights
        else:
            weights_mount = weights

        base_cmd = [
            "docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
            "-v", f"{staged_sub.resolve()}:/submission:ro",
            "--tmpfs", "/scratch:rw,size=512m",
        ]
        sample_obs = repo / "scripts" / "sample_obs"
        if sample_obs.is_dir() and not sample_obs.is_symlink():
            try:
                sample_obs.resolve(strict=True).relative_to(repo.resolve())
                if not _external_symlinks(sample_obs):
                    base_cmd += ["-v", f"{sample_obs.resolve()}:/sample_obs:ro"]
            except (OSError, ValueError, RuntimeError):
                pass
        if weights_mount is not None:
            ext_links = _external_symlinks(weights_mount)
            if ext_links:
                return [
                    CheckResult(
                        "docker",
                        "FAIL",
                        "weights_mount",
                        f"cannot bind-mount weights dir with external symlinks ({', '.join(ext_links[:5])}); "
                        "use `hf download --local-dir` or `cp -rL` first",
                    )
                ]
            base_cmd += ["-v", f"{weights_mount.resolve()}:/weights:ro"]

        # 1. rc_runtime --selfcheck against read-only staged /submission
        sc = subprocess.run(
            base_cmd + ["--entrypoint", "python3", image, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", "/submission"],
            capture_output=True, text=True, timeout=120,
        )
        ok_sc = sc.returncode == 0 and '"ok": true' in sc.stdout
        results.append(
            CheckResult(
                "docker", "PASS" if ok_sc else "FAIL", "rc_runtime_selfcheck",
                (sc.stdout.strip().splitlines()[-1] if sc.stdout.strip() else sc.stderr.strip()[-200:]),
            )
        )

        # 2. Isolated import of all policy/*.py modules (when policy/ exists)
        policy_dir = staged_sub / "policy"
        mods = (
            [
                "policy" if p.stem == "__init__" else f"policy.{p.stem}"
                for p in sorted(policy_dir.glob("*.py"))
            ]
            if policy_dir.is_dir()
            else []
        )
        if mods:
            imp_code = (
                "import importlib, json, sys\n"
                "sys.path.append('/submission')\n"
                f"mods = {mods!r}\n"
                "out = {}\n"
                "for m in mods:\n"
                "    try:\n"
                "        importlib.import_module(m)\n"
                "        out[m] = 'OK'\n"
                "    except Exception as e:\n"
                "        out[m] = f'FAIL: {type(e).__name__}: {e}'\n"
                "print(json.dumps(out))\n"
            )
            imp = subprocess.run(
                base_cmd + ["--entrypoint", "python3", image, "-I", "-c", imp_code],
                capture_output=True, text=True, timeout=120,
            )
            if imp.returncode == 0:
                parsed = json.loads(imp.stdout.strip().splitlines()[-1])
                failed = {k: v for k, v in parsed.items() if v != "OK"}
                if failed:
                    results.append(CheckResult("docker", "FAIL", "policy_imports", json.dumps(failed)))
                else:
                    results.append(CheckResult("docker", "PASS", "policy_imports", f"all {len(parsed)} policy/* modules imported offline"))
            else:
                results.append(CheckResult("docker", "FAIL", "policy_imports", imp.stderr.strip()[-300:]))

        # 3. Direct read-only rc_runtime /healthz + /readyz (load) + /act smoke test on /submission:ro
        if weights_mount is not None:
            st = subprocess.run(
                base_cmd + ["--entrypoint", "python3", image, "-I", "-c", _RO_SMOKE_HARNESS],
                capture_output=True, text=True, timeout=180,
            )
            last_line = (st.stdout.strip().splitlines() or [""])[-1]
            ok_st = st.returncode == 0 and last_line == "RO_SMOKE_PASS"
            detail = "rc_runtime /healthz, /readyz, /act passed on /submission:ro" if ok_st else (
                (st.stderr.strip() or st.stdout.strip())[-600:]
            )
            results.append(CheckResult("docker", "PASS" if ok_st else "FAIL", "ro_smoke_test", detail))
        else:
            results.append(
                CheckResult(
                    "docker",
                    "FAIL" if strict_entry else "WARN",
                    "ro_smoke_test",
                    f"skipped load()/act() execution for {entry_point!r}: pass --weights DIR to test offline inference",
                )
            )
    finally:
        if temp_weights is not None:
            shutil.rmtree(temp_weights, ignore_errors=True)
        if staged_sub is not None:
            shutil.rmtree(staged_sub.parent, ignore_errors=True)
    return results


def run_audit(
    repo: Path,
    weights: Path | None = None,
    docker: bool = False,
    image: str = DEFAULT_IMAGE,
    strict_entry: bool = False,
    ref: str | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    resolved_ref, ref_err = _resolve_git_ref(repo, ref)
    if ref_err is not None:
        return [CheckResult("repo", "FAIL", "git_ref", ref_err)]

    results.extend(audit_repo_limits(repo, ref=resolved_ref))
    if any(r.status == "FAIL" and r.name in ("repo_size", "file_count") for r in results):
        return results

    exported_dir: Path | None = None
    try:
        audit_root = repo
        if resolved_ref is not None:
            try:
                exported_dir = _export_git_ref(repo, resolved_ref)
            except ValueError as exc:
                results.append(CheckResult("repo", "FAIL", "symlinks", str(exc)))
                return results
            audit_root = exported_dir

        m_res, manifest = audit_manifest(audit_root, strict_entry=strict_entry)
        results.extend(m_res)
        entry = manifest.get("entry_point") if manifest else None
        results.extend(audit_policy_static(audit_root, entry_point=entry))
        if weights is not None:
            results.extend(audit_weights_dir(weights, entry))
        if docker:
            results.extend(audit_docker_offline(audit_root, image, weights, entry, strict_entry=strict_entry))
    finally:
        if exported_dir is not None:
            shutil.rmtree(exported_dir, ignore_errors=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--ref", default=None, help="git ref to audit (defaults to HEAD in git repos; fails if invalid)")
    parser.add_argument("--weights", type=Path, default=None, help="optional local weights directory to audit")
    parser.add_argument("--docker", action="store_true", help="run offline checks inside the pinned judged image")
    parser.add_argument("--image", default=os.environ.get("RC_IMAGE", DEFAULT_IMAGE))
    parser.add_argument("--strict-entry", action="store_true", help="fail if manifest.json still points to ExamplePolicy or smoke test is skipped")
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    args = parser.parse_args(argv)

    results = run_audit(args.repo, args.weights, args.docker, args.image, args.strict_entry, ref=args.ref)
    fails = [r for r in results if r.status == "FAIL"]
    warns = [r for r in results if r.status == "WARN"]

    if args.json:
        print(json.dumps({"ok": not fails, "fails": len(fails), "warns": len(warns), "results": [asdict(r) for r in results]}, indent=2))
    else:
        for r in results:
            print(f"[{r.status:4s}] {r.section}.{r.name}: {r.detail}")
        print(f"\nSummary: {len(results) - len(fails) - len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
