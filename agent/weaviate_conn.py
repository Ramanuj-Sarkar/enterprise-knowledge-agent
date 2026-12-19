"""
Single place that decides how we connect to Weaviate.

- If WEAVIATE_URL is set, connect to Weaviate Cloud (WCD) using that REST
  endpoint and WEAVIATE_API_KEY.
- Otherwise fall back to a local instance (docker compose), using the
  host/port/grpc_port arguments.
"""

import os

import weaviate
from weaviate.auth import AuthApiKey


def connect(host="localhost", port=8080, grpc_port=50051):
    url = os.environ.get("WEAVIATE_URL", "").strip()
    if url:
        api_key = os.environ.get("WEAVIATE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("WEAVIATE_URL is set but WEAVIATE_API_KEY is missing")
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=url, auth_credentials=AuthApiKey(api_key)
        )
    return weaviate.connect_to_local(host=host, port=port, grpc_port=grpc_port)
