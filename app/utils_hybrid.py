import numpy as np
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from .config import settings

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

def os_bm25(os_client: OpenSearch, query: str, k=24):
    res = os_client.search(index=settings.os_index, size=k, body={
        "query": { "multi_match": { "query": query, "fields": ["text^2","doc_id"] } }
    })
    hits = res["hits"]["hits"]
    return [{"id": h["_id"], "doc_id": h["_source"]["doc_id"], "t_id": h["_source"]["t_id"],
             "text": h["_source"]["text"], "score": h["_score"]} for h in hits]

def qdrant_vec(qc: QdrantClient, qvec: np.ndarray, k=24):
    res = qc.search(
        collection_name=settings.qdrant_collection,
        query_vector=qvec.tolist(),
        limit=k,
        with_payload=True
    )
    out=[]
    for p in res:
        meta = p.payload
        out.append({"id": meta["id"], "doc_id": meta["doc_id"], "t_id": meta["t_id"],
                    "text": meta["text"], "score": float(p.score)})
    return out

def rrf_fuse(bm25, vec, k=12, k_rrf=60):
    # Reciprocal Rank Fusion
    ranks = {}
    for i, item in enumerate(bm25):
        ranks.setdefault(item["id"], 0.0)
        ranks[item["id"]] += 1.0/(k_rrf + i + 1)
    for i, item in enumerate(vec):
        ranks.setdefault(item["id"], 0.0)
        ranks[item["id"]] += 1.0/(k_rrf + i + 1)
    
    meta={}
    for src in (bm25+vec):
        if src["id"] not in meta: meta[src["id"]] = src
    fused = sorted(meta.values(), key=lambda x: ranks[x["id"]], reverse=True)
    return fused[:k]
