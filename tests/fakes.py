"""Stand-ins for OpenAI, Weaviate and the embedding model."""

from types import SimpleNamespace as NS


def llm_response(text):
    return NS(
        choices=[NS(message=NS(content=text))],
        usage=NS(prompt_tokens=11, completion_tokens=3),
    )


class FakeOpenAI:
    """Returns the queued replies in order and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return llm_response(self.replies.pop(0))

    def user_prompts(self):
        return [call["messages"][-1]["content"] for call in self.calls]


class FakeEmbedder:
    def encode(self, text, **kwargs):
        if isinstance(text, list):
            return [FakeVector() for _ in text]
        return FakeVector()


class FakeVector:
    def tolist(self):
        return [0.1, 0.2]


def chunk(ticker="AAPL", index=0, text="Net sales rose.", score=0.9):
    return NS(
        properties={
            "ticker": ticker,
            "doc_id": "doc",
            "chunk_id": f"doc-{index}",
            "text": text,
        },
        metadata=NS(score=score),
    )


class FakeSearchCollection:
    def __init__(self, objects=()):
        self.objects = list(objects)
        self.queries = []
        self.query = NS(hybrid=self._hybrid)

    def _hybrid(self, **kwargs):
        self.queries.append(kwargs)
        return NS(objects=self.objects)


class FakeWeaviate:
    def __init__(self, collection):
        self.collections = NS(get=lambda name: collection)
        self.closed = False

    def close(self):
        self.closed = True
