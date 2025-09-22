from pydantic import BaseModel
import os

class Settings(BaseModel):
    host: str = os.getenv("HOST","0.0.0.0")
    port: int = int(os.getenv("PORT","9000"))

    os_host: str = os.getenv("OS_HOST","http://localhost:9200")
    os_index: str = os.getenv("OS_INDEX","docs_bm25")

    qdrant_host: str = os.getenv("QDRANT_HOST","localhost")
    qdrant_port: int = int(os.getenv("QDRANT_PORT","6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION","docs_vec")

    valkey_url: str = os.getenv("VALKEY_URL","redis://valkey:6379/0")

    openai_base_url: str = os.getenv("OPENAI_BASE_URL","http://localhost:8000")
    openai_api_key: str = os.getenv("OPENAI_API_KEY","dummy")

    emb_model: str = os.getenv("EMB_MODEL","intfloat/multilingual-e5-large")
    reranker_model: str = os.getenv("RERANKER_MODEL","BAAI/bge-reranker-v2-m3")

    target_lang: str = os.getenv("TARGET_LANG","id")

settings = Settings()
