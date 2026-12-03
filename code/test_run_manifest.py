import json

from run_manifest import build_manifest, redact_argv, redact_config, sha256_file, write_manifest


def test_redact_argv_handles_split_and_inline_secrets():
    result = redact_argv(["run", "--token", "abc", "--password=xyz", "--seed", "7",
                          "https://example.test?token=hidden"])
    assert result == ["run", "--token", "<redacted>", "<redacted-argument>", "--seed", "7",
                      "<redacted-argument>"]


def test_manifest_hashes_code_config_and_data(tmp_path):
    code = tmp_path / "run.py"
    data = tmp_path / "data.json"
    code.write_text("print('x')\n", encoding="utf-8")
    data.write_text("{}\n", encoding="utf-8")
    manifest = build_manifest(
        [code], config={"b": 2, "a": 1}, data_manifest=data, root=tmp_path,
        argv=["run", "--api-key", "secret"], timestamp="fixed")
    assert manifest["created_utc"] == "fixed"
    assert manifest["code"][0]["path"] == "run.py"
    assert manifest["code"][0]["sha256"] == sha256_file(code)
    assert manifest["data_manifest"]["sha256"] == sha256_file(data)
    assert manifest["argv"][-1] == "<redacted>"
    reordered = build_manifest(
        [code], config={"a": 1, "b": 2}, root=tmp_path, timestamp="fixed")
    assert manifest["config_sha256"] == reordered["config_sha256"]


def test_redact_config_is_recursive_and_does_not_mutate_safe_values():
    config = {"seed": 7, "auth": {"hf_token": "abc"},
              "items": [{"password": "xyz", "threshold": 0.5}]}
    assert redact_config(config) == {
        "seed": 7, "auth": {"hf_token": "<redacted>"},
        "items": [{"password": "<redacted>", "threshold": 0.5}],
    }


def test_write_manifest_is_complete_json(tmp_path):
    output = tmp_path / "nested" / "manifest.json"
    write_manifest(output, {"ok": True})
    assert json.loads(output.read_text(encoding="utf-8")) == {"ok": True}
    assert not output.with_name("manifest.json.tmp").exists()
