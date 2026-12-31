import json
from pathlib import Path

import pytest

from recsys.cli import main
from recsys.embedder import Embedder

PRODUCTS = Path(__file__).parent.parent / "data" / "products.csv"


class FakeModel:
    def encode(self, sentences):
        return [[float(len(s)), 1.0] for s in sentences]


def fake_embedder(model_name, batch_size):
    return Embedder(FakeModel(), batch_size)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_CACHE_DIR", str(tmp_path / "cache"))


def test_embed_writes_vectors_for_every_product(tmp_path, capsys):
    output = tmp_path / "out" / "embeddings.json"
    main(["embed", "--products", str(PRODUCTS), "--output", str(output)], fake_embedder)
    saved = json.loads(output.read_text())
    assert len(saved["product_ids"]) == len(saved["vectors"]) == 200
    assert saved["product_ids"][0] == "P0001"
    assert saved["model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert "Saved 200 embeddings" in capsys.readouterr().out


def test_embed_fills_the_disk_cache(tmp_path):
    main(
        ["embed", "--products", str(PRODUCTS), "--output", str(tmp_path / "a.json")], fake_embedder
    )
    assert any((tmp_path / "cache").rglob("*.json"))


def test_embed_uses_model_name_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_MODEL_NAME", "org/other-model")
    output = tmp_path / "embeddings.json"
    main(["embed", "--products", str(PRODUCTS), "--output", str(output)], fake_embedder)
    assert json.loads(output.read_text())["model"] == "org/other-model"


def test_missing_command_exits_with_usage_error():
    with pytest.raises(SystemExit) as error:
        main([], fake_embedder)
    assert error.value.code == 2


def test_embed_passes_batch_size_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_BATCH_SIZE", "16")
    seen = []

    def factory(model_name, batch_size):
        seen.append(batch_size)
        return fake_embedder(model_name, batch_size)

    main(["embed", "--products", str(PRODUCTS), "--output", str(tmp_path / "e.json")], factory)
    assert seen == [16]


def test_evaluate_prints_every_metric(tmp_path, capsys):
    embeddings = tmp_path / "embeddings.json"
    main(["embed", "--products", str(PRODUCTS), "--output", str(embeddings)], fake_embedder)
    capsys.readouterr()
    main(["evaluate", "--embeddings", str(embeddings), "--products", str(PRODUCTS), "--k", "5"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("User profile recommender")
    names = [line.split(":")[0] for line in lines[1:]]
    assert names == ["precision@5", "recall@5", "map@5", "ndcg@5"]
    assert all(0.0 <= float(line.split(": ")[1]) <= 1.0 for line in lines[1:])
