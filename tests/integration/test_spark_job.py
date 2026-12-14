"""Runs the real Spark job on tiny made-up files. Needs Java 17 or 21."""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import process_docs
from tests import ROOT


@unittest.skipUnless(os.environ.get("JAVA_HOME") or shutil.which("java"), "Java is not installed")
class SparkJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, work, ignore_errors=True)
        # the layout sec-edgar-downloader produces with download_details=True
        filing = work / "raw" / "sec-edgar-filings" / "AAPL" / "10-K" / "0000320193-25-000001"
        filing.mkdir(parents=True)
        body = "<html><body>" + "Services net sales increased during the year. " * 20 + "</body></html>"
        (filing / "primary-document.html").write_text(body)
        (filing / "full-submission.txt").write_text("<SEC-DOCUMENT> header\n" + body)

        # a filing with no primary document must still be ingested
        other = work / "raw" / "sec-edgar-filings" / "MSFT" / "10-K" / "0000789019-25-000002"
        other.mkdir(parents=True)
        (other / "full-submission.txt").write_text(body.replace("Services", "Cloud"))

        env = {
            "PYSPARK_PYTHON": sys.executable,
            "PYSPARK_DRIVER_PYTHON": sys.executable,
            "PYTHONPATH": str(ROOT / "ingestion"),
            "PYSPARK_SUBMIT_ARGS": "--driver-memory 1g pyspark-shell",
            "SPARK_LOCAL_IP": "127.0.0.1",
        }
        argv = ["process_docs.py", "--input", str(work / "raw"), "--output", str(work / "out")]
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, "argv", argv), \
             contextlib.redirect_stdout(io.StringIO()):
            process_docs.main()
        cls.chunks = pd.read_parquet(work / "out")

    def test_output_columns_and_metadata(self):
        self.assertEqual(list(self.chunks.columns), ["chunk_id", "doc_id", "ticker", "chunk_index", "text"])
        self.assertEqual(
            set(zip(self.chunks["ticker"], self.chunks["doc_id"])),
            {("AAPL", "0000320193-25-000001"), ("MSFT", "0000789019-25-000002")},
        )

    def test_chunk_ids_are_unique(self):
        self.assertEqual(sorted(self.chunks["chunk_id"]), sorted(set(self.chunks["chunk_id"])))


if __name__ == "__main__":
    unittest.main()
