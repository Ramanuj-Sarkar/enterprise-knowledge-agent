import contextlib
import io
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import run_eval
from tests import ROOT
from tests.fakes import FakeOpenAI


def grounded(answer="", tickers=(), ticker="N/A"):
    run = NS(outputs={"answer": answer, "tickers": list(tickers)})
    return run_eval.groundedness_evaluator(run, NS(outputs={"ticker": ticker}))["score"]


class CorrectnessTest(unittest.TestCase):
    def test_verdicts_map_to_scores(self):
        example = NS(inputs={"question": "q"}, outputs={"reference_answer": "r"})
        for verdict, score in [("CORRECT", 1.0), ("Partial.", 0.5), ("INCORRECT", 0.0), ("unsure", 0.0)]:
            with self.subTest(verdict=verdict), \
                 mock.patch.object(run_eval, "OpenAI", return_value=FakeOpenAI(verdict)):
                result = run_eval.correctness_evaluator(NS(outputs={"answer": "a"}), example)
                self.assertEqual(result["score"], score)


class GroundednessTest(unittest.TestCase):
    def test_recognised_refusal_passes_the_off_topic_question(self):
        self.assertEqual(grounded("I can't answer this."), 1.0)

    def test_confident_answer_fails_the_off_topic_question(self):
        self.assertEqual(grounded("Tariffs of 25% are the main risk."), 0.0)

    def test_normal_question_with_nothing_retrieved_fails(self):
        self.assertEqual(grounded(ticker="AAPL"), 0.0)

    def test_retrieving_the_expected_company_passes(self):
        self.assertEqual(grounded(tickers=["AAPL", "MSFT"], ticker="AAPL"), 1.0)

    def test_refusal_worded_as_not_enough_information_passes(self):
        self.assertEqual(grounded("The context does not contain enough information to answer."), 1.0)

    def test_refusal_with_a_curly_apostrophe_passes(self):
        self.assertEqual(grounded("I can’t answer this."), 1.0)

    def test_retrieving_only_another_company_fails(self):
        result = {"answer": "a", "trace": [], "retries": 0, "contexts": [{"ticker": "MSFT"}]}
        with mock.patch.object(run_eval, "run_agent", return_value=result):
            run = NS(outputs=run_eval.target({"question": "q"}))
        score = run_eval.groundedness_evaluator(run, NS(outputs={"ticker": "AAPL"}))["score"]
        self.assertEqual(score, 0.0)


class DatasetTest(unittest.TestCase):
    examples = [{"question": "q", "reference_answer": "r", "ticker": "AAPL"}]

    def ensure(self, exists):
        client = mock.Mock()
        client.has_dataset.return_value = exists
        client.read_dataset.return_value = client.create_dataset.return_value = NS(id="ds")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_eval.ensure_dataset(client, self.examples), "ds")
        return client

    def test_existing_dataset_is_reused(self):
        client = self.ensure(exists=True)
        client.create_dataset.assert_not_called()
        client.create_examples.assert_not_called()

    def test_missing_dataset_is_created_with_the_examples(self):
        client = self.ensure(exists=False)
        client.create_examples.assert_called_once_with(
            inputs=[{"question": "q"}],
            outputs=[{"reference_answer": "r", "ticker": "AAPL"}],
            dataset_id="ds",
        )

    def test_eval_set_file_is_well_formed(self):
        examples = run_eval.load_eval_set(str(ROOT / "eval" / "eval_set.jsonl"))
        self.assertTrue(examples)
        for example in examples:
            self.assertEqual(set(example), {"question", "reference_answer", "ticker"})


if __name__ == "__main__":
    unittest.main()
