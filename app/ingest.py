from .utils_labeler import label_document
from .utils_store import get_os, ensure_os_index, get_qdrant, ensure_qdrant_collection, get_kv
from .utils_hybrid import Embedder
from .config import settings
from opensearchpy import helpers
import hashlib, re
import uuid

def ingest_doc(doc_id: str, raw_text: str, emb: Embedder):
    labeled, nt_map = label_document(raw_text)

    kv = get_kv()
    kv.hset(f"layout:{doc_id}", mapping={"labeled": labeled})
    kv.set(f"ntmap:{doc_id}", repr(nt_map))  # sederhana; produksi: pakai msgpack/json

    T_RE = re.compile(r'\[\[T:(\d+)\]\](.*?)\[\[/T\]\]', re.S)
    segs = []
    for m in T_RE.finditer(labeled):
        t_id = int(m.group(1))
        text = m.group(2)
        if not text: 
            continue
        checksum = hashlib.md5(text.encode()).hexdigest()
        segs.append({"doc_id": doc_id, "t_id": t_id, "text": text, "checksum": checksum})

    # Index to OpenSearch (BM25)
    os_client = get_os()
    ensure_os_index(os_client)
    actions = [{
        "_index": settings.os_index,
        "_id": f"{doc_id}:T:{s['t_id']}",
        "_source": {"doc_id": doc_id, "t_id": s["t_id"], "text": s["text"], "lang_src": "auto"}
    } for s in segs]
    helpers.bulk(os_client, actions)

    # Index to Qdrant (vector)
    qc = get_qdrant()
    ensure_qdrant_collection(qc, emb.dim)
    vectors = emb.encode([s["text"] for s in segs])
    points=[]
    for vec, s in zip(vectors, segs):
        pid = uuid.uuid5(uuid.NAMESPACE_URL, f"{s['doc_id']}:T:{s['t_id']}")
        points.append({
            "id": str(pid),
            "vector": vec.tolist(),
            "payload": {
                "id": f"{s['doc_id']}:T:{s['t_id']}",
                "doc_id": s["doc_id"],
                "t_id": s["t_id"],
                "text": s["text"]
            }
        })
    qc.upsert(collection_name=settings.qdrant_collection, points=points)

    return {"doc_id": doc_id, "segments_indexed": len(segs)}
