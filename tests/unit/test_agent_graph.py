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
        state = self.run_agent("SUFFICIENT", "the answer [1]", "[1]: SUPPORTED")
        self.assertEqual(state["retries"], 0)
        self.assertEqual(state["answer"], "the answer [1]")
        self.assertEqual(self.searched(), [QUESTION])
        self.assertEqual(len(self.llm.calls), 3)  # judge, generate, citation check

    def test_one_rejection_reformulates_once(self):
        state = self.run_agent("INSUFFICIENT", "  services net sales drivers \n", "SUFFICIENT", "answer")
        self.assertEqual(state["retries"], 1)
        self.assertTrue(state["is_sufficient"])
        self.assertEqual(self.searched(), [QUESTION, "services net sales drivers"])

    def test_constant_rejection_stops_at_max_retries_and_still_answers(self):
        state = self.run_agent("INSUFFICIENT", "q2", "INSUFFICIENT", "q3", "INSUFFICIENT", "best effort")
        self.assertEqual(state["retries"], graph.MAX_RETRIES)
        self.assertFalse(state["is_sufficient"])
        self.assertTrue(state["answer"].startswith("best effort"))
        self.assertIn("not judged sufficient", state["answer"])
        self.assertIn("after 3 search attempts", state["answer"])
        self.assertEqual(self.searched(), [QUESTION, "q2", "q3"])

    def test_sufficient_answer_carries_no_unverified_note(self):
        state = self.run_agent("SUFFICIENT", "plain answer")
        self.assertEqual(state["answer"], "plain answer")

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


class TickerScopingTest(unittest.TestCase):
    def run_agent(self, question, objects, *replies):
        self.llm = FakeOpenAI(*replies)
        self.collection = FakeSearchCollection(objects)
        with mock.patch.object(graph, "OpenAI", return_value=self.llm), \
             mock.patch.object(graph, "SentenceTransformer", return_value=FakeEmbedder()), \
             mock.patch.object(graph.weaviate, "connect_to_local",
                               return_value=FakeWeaviate(self.collection)):
            return graph.run_agent(question)

    def test_named_company_filters_retrieval(self):
        state = self.run_agent("What drove Apple's Services revenue?", [chunk("AAPL")],
                               "SUFFICIENT", "answer")
        self.assertEqual(state["target_ticker"], "AAPL")
        self.assertIsNotNone(self.collection.queries[0]["filters"])

    def test_no_company_means_no_filter(self):
        self.run_agent(QUESTION, [chunk("AAPL")], "SUFFICIENT", "answer")
        self.assertIsNone(self.collection.queries[0]["filters"])

    def test_comparison_is_not_filtered(self):
        state = self.run_agent("Compare Apple and Microsoft cloud revenue", [chunk()],
                               "SUFFICIENT", "answer")
        self.assertIsNone(state["target_ticker"])

    def test_wrong_company_chunks_are_dropped_even_if_search_returns_them(self):
        state = self.run_agent("What are Apple's segments?", [chunk("MSFT")],
                               "INSUFFICIENT", "q2", "INSUFFICIENT", "q3", "INSUFFICIENT", "ans")
        self.assertEqual(state["contexts"], [])

    def test_judge_prompt_names_the_target_company_and_labels_tickers(self):
        self.run_agent("What are Apple's segments?", [chunk("AAPL")], "SUFFICIENT", "answer")
        judge_prompt = self.llm.user_prompts()[0]
        self.assertIn("only passages with Ticker: AAPL count", judge_prompt)
        self.assertIn("(Ticker: AAPL)", judge_prompt)


class CitationCheckTest(unittest.TestCase):
    def run_agent(self, *replies):
        self.llm = FakeOpenAI(*replies)
        collection = FakeSearchCollection([chunk(index=0), chunk(index=1, text="Services grew.")])
        with mock.patch.object(graph, "OpenAI", return_value=self.llm), \
             mock.patch.object(graph, "SentenceTransformer", return_value=FakeEmbedder()), \
             mock.patch.object(graph.weaviate, "connect_to_local",
                               return_value=FakeWeaviate(collection)):
            return graph.run_agent(QUESTION)

    def test_supported_citations_leave_the_answer_untouched(self):
        state = self.run_agent("SUFFICIENT", "A [1] and B [2].", "[1]: SUPPORTED\n[2]: SUPPORTED")
        self.assertEqual(state["citation_check"]["status"], "verified")
        self.assertEqual(state["answer"], "A [1] and B [2].")

    def test_nonexistent_citation_is_flagged_and_not_sent_to_the_checker(self):
        state = self.run_agent("SUFFICIENT", "A [1] and B [7].", "[1]: SUPPORTED")
        self.assertEqual(state["citation_check"]["status"], "failed")
        self.assertEqual(state["citation_check"]["nonexistent"], [7])
        self.assertNotIn("[7] (Ticker", self.llm.user_prompts()[-1])
        self.assertIn("[7] could not be verified", state["answer"])

    def test_unsupported_citation_is_flagged(self):
        state = self.run_agent("SUFFICIENT", "A [1] and B [2].", "[1]: SUPPORTED\n[2]: UNSUPPORTED")
        self.assertEqual(state["citation_check"]["unsupported"], [2])
        self.assertIn("[2] could not be verified", state["answer"])

    def test_citation_the_checker_skipped_counts_as_unsupported(self):
        state = self.run_agent("SUFFICIENT", "A [1] and B [2].", "[1]: SUPPORTED")
        self.assertEqual(state["citation_check"]["unsupported"], [2])

    def test_grouped_citations_are_parsed(self):
        state = self.run_agent("SUFFICIENT", "A [1, 2].", "[1]: SUPPORTED\n[2]: SUPPORTED")
        self.assertEqual(state["citation_check"]["cited"], [1, 2])

    def test_uncited_answer_makes_no_extra_llm_call(self):
        state = self.run_agent("SUFFICIENT", "The context does not say.")
        self.assertEqual(state["citation_check"]["status"], "uncited")
        self.assertEqual(len(self.llm.calls), 2)


if __name__ == "__main__":
    unittest.main()
