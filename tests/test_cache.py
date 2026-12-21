from recsys.cache import CachedEmbedder
from recsys.embedder import Embedder


class CountingModel:
    def __init__(self):
        self.encoded = []

    def encode(self, sentences):
        self.encoded.extend(sentences)
        return [[float(len(s))] for s in sentences]


def make(tmp_path, model=None, name="org/model"):
    model = model or CountingModel()
    return CachedEmbedder(Embedder(model), name, tmp_path), model


def test_second_call_reads_from_disk(tmp_path):
    cache, model = make(tmp_path)
    first = cache.embed(["abc", "de"])
    second = cache.embed(["abc", "de"])
    assert first == second == [[3.0], [2.0]]
    assert model.encoded == ["abc", "de"]


def test_only_missing_texts_are_computed(tmp_path):
    cache, model = make(tmp_path)
    cache.embed(["abc"])
    assert cache.embed(["abc", "de"]) == [[3.0], [2.0]]
    assert model.encoded == ["abc", "de"]


def test_duplicate_texts_are_encoded_once_and_order_is_kept(tmp_path):
    cache, model = make(tmp_path)
    assert cache.embed(["b", "aa", "b"]) == [[1.0], [2.0], [1.0]]
    assert model.encoded == ["b", "aa"]


def test_cache_survives_a_new_instance(tmp_path):
    make(tmp_path)[0].embed(["abc"])
    cache, model = make(tmp_path)
    assert cache.embed(["abc"]) == [[3.0]]
    assert model.encoded == []


def test_different_models_do_not_share_entries(tmp_path):
    make(tmp_path, name="org/one")[0].embed(["abc"])
    cache, model = make(tmp_path, name="org/two")
    cache.embed(["abc"])
    assert model.encoded == ["abc"]


def test_corrupt_entry_is_recomputed(tmp_path):
    cache, model = make(tmp_path)
    cache.embed(["abc"])
    next(cache.directory.glob("*.json")).write_text("not json")
    assert cache.embed(["abc"]) == [[3.0]]
    assert model.encoded == ["abc", "abc"]


def test_empty_input(tmp_path):
    cache, model = make(tmp_path)
    assert cache.embed([]) == []
    assert model.encoded == []
