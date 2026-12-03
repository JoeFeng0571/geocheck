"""Content-addressed provenance manifest for local and AutoDL experiment runs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SENSITIVE_FLAGS = {
    "--token", "--hf-token", "--access-token", "--auth-token", "--password",
    "--api-key", "--api_key", "--secret",
}
SENSITIVE_KEYS = ("token", "password", "secret", "api_key", "api-key", "authorization")


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def redact_argv(argv):
    argv = [str(value) for value in argv]
    redacted = []
    hide_next = False
    for value in argv:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        lower = value.lower()
        if any(marker in lower for marker in
               ("token=", "password=", "api_key=", "api-key=", "secret=")):
            redacted.append("<redacted-argument>")
            continue
        if lower in SENSITIVE_FLAGS:
            redacted.append(value)
            hide_next = True
            continue
        if any(lower.startswith(flag + "=") for flag in SENSITIVE_FLAGS):
            redacted.append(value.split("=", 1)[0] + "=<redacted>")
            continue
        redacted.append(value)
    return redacted


def redact_config(value):
    """Recursively redact secret-bearing configuration keys before serialization."""
    if isinstance(value, dict):
        return {str(key): ("<redacted>" if any(part in str(key).lower()
                                               for part in SENSITIVE_KEYS)
                           else redact_config(item))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_config(item) for item in value]
    return value


def _git_revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _packages(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(code_paths, *, config=None, data_manifest=None, model=None,
                   model_revision=None, argv=None, root=None, timestamp=None):
    root = Path(root or Path.cwd()).resolve()
    records = []
    for raw_path in sorted({str(Path(path)) for path in code_paths}):
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"code path is not a file: {path}")
        try:
            display = str(path.relative_to(root))
        except ValueError:
            display = str(path)
        records.append({"path": display.replace("\\", "/"), "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)})
    config = redact_config(config or {})
    canonical_config = json.dumps(config, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=True).encode("ascii")
    if data_manifest is not None:
        data_manifest = Path(data_manifest).resolve()
        if not data_manifest.is_file():
            raise ValueError("data_manifest must be an existing file")
        data_record = {"path": str(data_manifest), "bytes": data_manifest.stat().st_size,
                       "sha256": sha256_file(data_manifest)}
    else:
        data_record = None
    timestamp = timestamp or datetime.now(timezone.utc).isoformat()
    return {
        "schema": "geocheck-run-manifest-v1",
        "created_utc": timestamp,
        "argv": redact_argv(argv if argv is not None else sys.argv),
        "root": str(root),
        "git_revision": _git_revision(root),
        "code": records,
        "config": config,
        "config_sha256": hashlib.sha256(canonical_config).hexdigest(),
        "data_manifest": data_record,
        "model": {"name": model, "revision": model_revision},
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "packages": _packages(("numpy", "scipy", "torch", "transformers",
                                    "huggingface-hub", "scikit-learn")),
        },
    }


def write_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", nargs="+", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = (json.loads(args.config.read_text(encoding="utf-8"))
              if args.config else {})
    manifest = build_manifest(
        args.code, config=config, data_manifest=args.data_manifest,
        model=args.model, model_revision=args.model_revision)
    write_manifest(args.output, manifest)
    print(json.dumps({"output": str(args.output), "config_sha256": manifest["config_sha256"],
                      "code_files": len(manifest["code"]),
                      "git_revision": manifest["git_revision"]}, indent=2))


if __name__ == "__main__":
    main()
