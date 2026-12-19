import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
import weaviate_conn  # noqa: E402


class ConnectTests(unittest.TestCase):
    def test_local_when_no_url(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(weaviate_conn.weaviate, "connect_to_local") as local:
            weaviate_conn.connect("h", 1, 2)
        local.assert_called_once_with(host="h", port=1, grpc_port=2)

    def test_cloud_when_url_set(self):
        env = {"WEAVIATE_URL": "https://x.weaviate.cloud", "WEAVIATE_API_KEY": "k"}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(weaviate_conn.weaviate, "connect_to_weaviate_cloud") as cloud:
            weaviate_conn.connect()
        self.assertEqual(cloud.call_args.kwargs["cluster_url"], "https://x.weaviate.cloud")

    def test_missing_key_raises(self):
        with mock.patch.dict(os.environ, {"WEAVIATE_URL": "https://x"}, clear=True):
            with self.assertRaises(RuntimeError):
                weaviate_conn.connect()
