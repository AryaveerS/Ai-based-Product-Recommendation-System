import builtins

import pytest

from recsys.embedder import Embedder


class FakeModel:
    """Encodes a text as [length, vowel count] and records each batch."""

    def __init__(self):
        self.batches = []

    def encode(self, sentences):
        self.batches.append(list(sentences))
        return [[len(s), sum(c in "aeiou" for c in s)] for s in sentences]


def test_embeds_texts_in_order_as_float_lists():
    vectors = Embedder(FakeModel()).embed(["abc", "hello"])
    assert vectors == [[3.0, 1.0], [5.0, 2.0]]
    assert all(isinstance(value, float) for vector in vectors for value in vector)


def test_splits_work_into_batches():
    model = FakeModel()
    Embedder(model, batch_size=2).embed(["a", "b", "c", "d", "e"])
    assert model.batches == [["a", "b"], ["c", "d"], ["e"]]


def test_empty_input_does_not_call_the_model():
    model = FakeModel()
    assert Embedder(model).embed([]) == []
    assert model.batches == []


def test_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        Embedder(FakeModel(), batch_size=0)


def test_from_pretrained_explains_missing_extra(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="embeddings"):
        Embedder.from_pretrained("any-model")
