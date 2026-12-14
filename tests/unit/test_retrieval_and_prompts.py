import unittest

import chain
from agent_prompts import build_judge_prompt, build_reformulate_prompt
from prompts import build_user_prompt
from tests.fakes import FakeEmbedder, FakeOpenAI, FakeSearchCollection, chunk

CONTEXTS = [
    {"ticker": "AAPL", "chunk_id": "a-0", "text": "first passage"},
    {"ticker": "MSFT", "chunk_id": "m-3", "text": "second passage"},
]


class RetrieveTest(unittest.TestCase):
    def test_results_are_mapped_and_search_is_hybrid(self):
        collection = FakeSearchCollection([chunk("AAPL", 2, "text", 0.7)])
        contexts = chain.retrieve_context(collection, FakeEmbedder(), "q")
        self.assertEqual(contexts, [
            {"ticker": "AAPL", "doc_id": "doc", "chunk_id": "doc-2", "text": "text", "score": 0.7}
        ])
        query = collection.queries[0]
        self.assertEqual((query["query"], query["vector"]), ("q", [0.1, 0.2]))
        self.assertEqual((query["limit"], query["alpha"]), (chain.TOP_K, chain.HYBRID_ALPHA))
        self.assertTrue(query["return_metadata"].score)

    def test_missing_scores_are_allowed(self):
        obj = chunk()
        obj.metadata = None
        contexts = chain.retrieve_context(FakeSearchCollection([obj]), FakeEmbedder(), "q")
        self.assertIsNone(contexts[0]["score"])


class GenerateTest(unittest.TestCase):
    def test_no_context_means_no_llm_call(self):
        llm = FakeOpenAI()
        answer = chain.generate_answer(llm, "q", [])
        self.assertIn("can't answer", answer)
        self.assertEqual(llm.calls, [])

    def test_context_and_question_are_sent(self):
        llm = FakeOpenAI("answer [1]")
        self.assertEqual(chain.generate_answer(llm, "the question", CONTEXTS), "answer [1]")
        self.assertIn("first passage", llm.user_prompts()[0])
        self.assertIn("the question", llm.user_prompts()[0])


class PromptTest(unittest.TestCase):
    def test_citation_numbers_start_at_one_and_follow_source_order(self):
        prompt = build_user_prompt("q", CONTEXTS)
        self.assertIn("[1] (Ticker: AAPL, Chunk: a-0)\nfirst passage", prompt)
        self.assertIn("[2] (Ticker: MSFT, Chunk: m-3)\nsecond passage", prompt)

    def test_judge_prompt_says_when_nothing_was_retrieved(self):
        self.assertIn("(nothing retrieved)", build_judge_prompt("q", []))

    def test_reformulate_prompt_truncates_the_example_passage(self):
        prompt = build_reformulate_prompt("original", "previous", [{"text": "a" * 150 + "TAIL"}])
        self.assertIn("original", prompt)
        self.assertIn("previous", prompt)
        self.assertNotIn("TAIL", prompt)
        self.assertIn("No relevant results", build_reformulate_prompt("o", "p", []))


if __name__ == "__main__":
    unittest.main()
