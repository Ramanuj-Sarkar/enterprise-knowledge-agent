import unittest
from unittest import mock

import graph
from tests.fakes import FakeEmbedder, FakeOpenAI, FakeSearchCollection, FakeWeaviate, chunk

QUESTION = "What drove Services revenue?"


class AgentRoutingTest(unittest.TestCase):
    def run_agent(self, *replies):
        self.llm = FakeOpenAI(*replies)
        self.collection = FakeSearchCollection([chunk()])
        self.weaviate = FakeWeaviate(self.collection)
        with mock.patch.object(graph, "OpenAI", return_value=self.llm), \
             mock.patch.object(graph, "SentenceTransformer", return_value=FakeEmbedder()), \
             mock.patch.object(graph.weaviate, "connect_to_local", return_value=self.weaviate):
            return graph.run_agent(QUESTION)

    def searched(self):
        return [q["query"] for q in self.collection.queries]

    def test_sufficient_first_time_skips_reformulation(self):
        state = self.run_agent("SUFFICIENT", "the answer [1]")
        self.assertEqual(state["retries"], 0)
        self.assertEqual(state["answer"], "the answer [1]")
        self.assertEqual(self.searched(), [QUESTION])
        self.assertEqual(len(self.llm.calls), 2)

    def test_one_rejection_reformulates_once(self):
        state = self.run_agent("INSUFFICIENT", "  services net sales drivers \n", "SUFFICIENT", "answer")
        self.assertEqual(state["retries"], 1)
        self.assertTrue(state["is_sufficient"])
        self.assertEqual(self.searched(), [QUESTION, "services net sales drivers"])

    def test_constant_rejection_stops_at_max_retries_and_still_answers(self):
        state = self.run_agent("INSUFFICIENT", "q2", "INSUFFICIENT", "q3", "INSUFFICIENT", "best effort")
        self.assertEqual(state["retries"], graph.MAX_RETRIES)
        self.assertFalse(state["is_sufficient"])
        self.assertEqual(state["answer"], "best effort")
        self.assertEqual(self.searched(), [QUESTION, "q2", "q3"])

    def test_judge_and_answer_use_the_original_question(self):
        self.run_agent("INSUFFICIENT", "rewritten", "SUFFICIENT", "answer")
        first_judge, _, second_judge, generate = self.llm.user_prompts()
        for prompt in (first_judge, second_judge, generate):
            self.assertIn(QUESTION, prompt)
            self.assertNotIn("rewritten", prompt)

    def test_verdict_parsing(self):
        for verdict, expected in [("SUFFICIENT", True), ("Sufficient.", True), (" sufficient\n", True)]:
            with self.subTest(verdict=verdict):
                self.assertEqual(self.run_agent(verdict, "answer")["is_sufficient"], expected)
        state = self.run_agent("Insufficient.", "q2", "SUFFICIENT", "answer")
        self.assertEqual(state["retries"], 1)

    def test_connection_is_closed_when_a_call_fails(self):
        with self.assertRaises(IndexError):  # no replies queued
            self.run_agent()
        self.assertTrue(self.weaviate.closed)


if __name__ == "__main__":
    unittest.main()
