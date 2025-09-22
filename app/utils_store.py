from opensearchpy import OpenSearch
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import redis
import os
from .config import settings
from urllib.parse import urlparse

def get_os():
    admin_pw = os.getenv("OPENSEARCH_INITIAL_ADMIN_PASSWORD")
    parsed = urlparse(settings.os_host)
    # Fallbacks if OS_HOST is just host:port without scheme
    scheme = parsed.scheme or "http"
    host = parsed.hostname or settings.os_host
    port = parsed.port or (443 if scheme == "https" else 9200)
    use_ssl = scheme == "https"
    return OpenSearch(
        hosts=[{"host": host, "port": port, "scheme": scheme}],
        basic_auth=("admin", admin_pw),
        use_ssl=use_ssl,
        verify_certs=False,
        ssl_assert_hostname=False,
        ssl_show_warn=False,
    )

def ensure_os_index(os_client):
    if not os_client.indices.exists(settings.os_index):
        os_client.indices.create(
            index=settings.os_index,
            body={"settings": {"index": {"number_of_shards": 1}},
                  "mappings": {"properties": {
                      "doc_id": {"type": "keyword"},
                      "t_id": {"type": "integer"},
                      "text": {"type": "text"},
                      "lang_src": {"type": "keyword"}
                  }}}
        )

def get_qdrant():
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

def ensure_qdrant_collection(qc: QdrantClient, dim: int):
    cols = qc.get_collections().collections
    names = [c.name for c in cols]
    if settings.qdrant_collection not in names:
        qc.recreate_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )

def get_kv():
    return redis.from_url(settings.valkey_url)
