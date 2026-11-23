from scripts.experiments import run_encoder_matrix


def test_source_snapshot_ignores_generated_package_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_encoder_matrix, "REPO", tmp_path)
    source_names = {
        "src/acd_benchmark/model.py",
        "CybORG/CybORG/env.py",
        "scripts/train.py",
        "configs/train.json",
        "tests/test_model.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
    }
    generated_names = {
        "CybORG/build/lib/CybORG/env.py",
        "CybORG/CybORG.egg-info/PKG-INFO",
        "src/acd_benchmark.egg-info/SOURCES.txt",
        "src/dist/package.whl",
        "src/wheels/package.whl",
        "src/acd_benchmark/__pycache__/model.pyc",
    }
    for name in source_names | generated_names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source\n")

    paths = run_encoder_matrix.source_files()
    assert {str(path.relative_to(tmp_path)) for path in paths} == source_names
    before = run_encoder_matrix.fingerprint(paths)
    for name in generated_names:
        (tmp_path / name).write_text("regenerated at another install location\n")
    assert run_encoder_matrix.fingerprint(run_encoder_matrix.source_files()) == before

    (tmp_path / "src/acd_benchmark/model.py").write_text("changed source\n")
    assert run_encoder_matrix.fingerprint(run_encoder_matrix.source_files()) != before
