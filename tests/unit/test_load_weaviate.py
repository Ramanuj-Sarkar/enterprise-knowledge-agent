import contextlib
import io
import unittest
import uuid
from types import SimpleNamespace as NS

import pandas as pd

import load_weaviate
from tests.fakes import FakeEmbedder

CHUNKS = pd.DataFrame([
    {"chunk_id": f"d-{i}", "doc_id": "d", "ticker": "AAPL", "chunk_index": i, "text": f"text {i}"}
    for i in range(3)
])


class FakeStore:
    """Like Weaviate: an object with a known UUID is replaced, otherwise added."""

    def __init__(self):
        self.objects = {}
        self.batch = NS(fixed_size=self._fixed_size, failed_objects=[])

    @contextlib.contextmanager
    def _fixed_size(self, batch_size):
        yield self

    def add_object(self, properties, vector, uuid=None):
        self.objects[str(uuid) if uuid else self._new_id()] = properties

    @staticmethod
    def _new_id():
        return str(uuid.uuid4())


def load(store):
    with contextlib.redirect_stdout(io.StringIO()):
        load_weaviate.embed_and_upsert(store, CHUNKS, FakeEmbedder())


class UpsertTest(unittest.TestCase):
    def test_every_row_is_stored_with_its_properties(self):
        store = FakeStore()
        load(store)
        stored = sorted(store.objects.values(), key=lambda p: p["chunk_index"])
        self.assertEqual(stored, CHUNKS.to_dict("records"))

    def test_loading_twice_adds_nothing(self):
        store = FakeStore()
        load(store)
        load(store)
        self.assertEqual(len(store.objects), len(CHUNKS))


if __name__ == "__main__":
    unittest.main()
