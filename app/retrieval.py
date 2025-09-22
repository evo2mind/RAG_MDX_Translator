# app/retrieval.py
import re, json, ast, httpx, time, json
from .config import settings
from .utils_store import get_os, get_qdrant, get_kv
from .utils_hybrid import Embedder, os_bm25, qdrant_vec, rrf_fuse
from .reranker import CrossEncoderReranker
from .prompts import system_prompt, json_prompt
from .postprocess import finalize
from .utils_labeler import extract_T_segments

T_TAG  = re.compile(r'\[\[T:(\d+)\]\](.*?)\[\[/T\]\]', re.S)
NT_TAG = re.compile(r'\[\[NT:(\d+):[a-z]+\]\](.*?)\[\[/NT\]\]', re.S)

def _get_llm_model_id(base_url: str, headers: dict) -> str:
    with httpx.Client(base_url=base_url, headers=headers, timeout=30) as c:
        r = c.get("models")
        r.raise_for_status()
        data = r.json()
        # Ambil model pertama
        models = data.get("data") or []
        if not models:
            raise RuntimeError("LLM server /v1/models returned empty list")
        return models[0]["id"]

def _normalize_lang(lang: str) -> str:
    m = {
        "id": "Indonesian (Bahasa Indonesia)",
        "en": "English"
    }
    return m.get(lang.lower().strip(), lang)

def _unwrap_fence(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    if s.startswith("```") and s.endswith("```"):
        return s[3:-3].strip()
    return s

def _find_braced(s: str) -> str:
    first = s.find("{")
    if first == -1:
        return s
    depth = 0
    for i, ch in enumerate(s[first:], start=first):
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[first:i+1]
    return s[first:]  # fallback

def _relaxed_json_parse(text: str) -> dict:
    """
    Coba parse JSON dari output model yang suka 'nakal':
    - buang code fences/prefix-suffix
    - ekstrak blok {...} terluar
    - coba json.loads
    - jika gagal: coba ast.literal_eval setelah normalisasi kutip
    """
    if text is None:
        raise ValueError("Empty model output")

    s = _unwrap_fence(text)
    s = _find_braced(s)

    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

    try:
        return json.loads(s)
    except Exception:
        pass

    def _quote_keys_vals(m):
        inner = m.group(0)
        return inner.replace("'", '"')

    s2 = re.sub(r"\{[^}]*\}", _quote_keys_vals, s, count=1)

    try:
        return json.loads(s2)
    except Exception:
        pass

    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            # pastikan keys string
            return {str(k): ("" if v is None else (str(v) if not isinstance(v, str) else v)) for k, v in obj.items()}
    except Exception:
        pass

    raise ValueError(f"Model did not return parseable JSON: {text[:20000]}...")

def _json_only(text: str) -> str:
    s = text.find("{"); e = text.rfind("}")
    return text[s:e+1] if (s!=-1 and e!=-1 and e>s) else text

def _subset_layout_keep_neighbors(labeled: str, keep_t_ids: set[int]) -> str:
    """Keep only chosen [[T]] segments and their immediate [[NT]] neighbors, preserving order."""
    spans = []
    i = 0
    while i < len(labeled):
        m_t = T_TAG.search(labeled, i)
        m_nt = NT_TAG.search(labeled, i)
        m = None
        if m_t and m_nt:
            m = m_t if m_t.start() < m_nt.start() else m_nt
        else:
            m = m_t or m_nt
        if not m:
            break
        if m.re is T_TAG:
            tid = int(m.group(1)); body = m.group(2); raw = m.group(0)
            spans.append(("T", tid, body, raw))
        else:
            nid = int(m.group(1)); body = m.group(2); raw = m.group(0)
            spans.append(("NT", nid, body, raw))
        i = m.end()

    keep = [False]*len(spans)
    for idx,(typ,tid,_,_) in enumerate(spans):
        if typ=="T" and tid in keep_t_ids:
            keep[idx] = True
            if idx-1 >= 0 and spans[idx-1][0]=="NT": keep[idx-1]=True
            if idx+1 < len(spans) and spans[idx+1][0]=="NT": keep[idx+1]=True

    out=[]
    for k,(typ,tid,body,raw) in zip(keep,spans):
        if not k: continue
        out.append(raw if typ=="NT" else f"[[T:{tid}]]{body}[[/T]]")
    return "".join(out) if out else ""

def _apply_mapping_to_full(labeled_full: str, mapping: dict[str, str], allowed_t_ids: set[int]) -> str:
    """Replace only allowed [[T]] segments with mapped translations; keep others unchanged."""
    def repl(m):
        tid = int(m.group(1)); body = m.group(2)
        if tid in allowed_t_ids and str(tid) in mapping:
            return f"[[T:{tid}]]{mapping[str(tid)]}[[/T]]"
        return m.group(0)
    return T_TAG.sub(repl, labeled_full)

def _post_chat(client: httpx.Client, payload: dict, retries: int = 2) -> str:
    last = None
    for i in range(retries + 1):
        try:
            r = client.post("chat/completions", json=payload, timeout=None) 
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except (httpx.ReadTimeout, httpx.ConnectError) as e:
            last = e; time.sleep(1.0 * (i + 1))
        except httpx.HTTPStatusError as e:
            body = (r.text or "")[:600]
            raise httpx.HTTPStatusError(f"{e}. Body: {body}", request=r.request, response=r)
    raise RuntimeError(f"LLM request failed after retries: {last}")


class RAGTranslate:
    def __init__(self):
        self.emb = Embedder(settings.emb_model)
        self.reranker = CrossEncoderReranker(settings.reranker_model)
        self.os_client = get_os()
        self.qc = get_qdrant()
        self.kv = get_kv()

        self.base_url = settings.openai_base_url.rstrip('/') + '/'
        self.headers  = {}
        
        self.model_id = _get_llm_model_id(self.base_url, self.headers)
        print(f"[boot] LLM model_id = {self.model_id}")

    def search(self, query: str, k_bm25=24, k_vec=24, k_final=8):
        qvec = self.emb.encode([query])[0]
        bm25 = os_bm25(self.os_client, query, k=k_bm25)
        vec  = qdrant_vec(self.qc, qvec, k=k_vec)
        fused = rrf_fuse(bm25, vec, k=24)
        docs  = [f["text"] for f in fused]
        reranked = self.reranker.rerank(query, docs, top_n=k_final)
        chosen=[]
        for d in reranked:
            for f in fused:
                if f["text"] == d:
                    chosen.append(f); break
        return chosen[:k_final]

    def build_and_translate(self, query: str, target_lang: str | None = None):
        target_lang = _normalize_lang(target_lang or settings.target_lang)
        hits = self.search(query)
        if not hits:
            return {"output": "", "note": "no hits"}

        primary_doc = hits[0]["doc_id"]
        t_ids = {h["t_id"] for h in hits if h["doc_id"] == primary_doc}

        labeled_full = self.kv.hget(f"layout:{primary_doc}", "labeled")
        nt_map_raw   = self.kv.get(f"ntmap:{primary_doc}")
        if labeled_full is None or nt_map_raw is None:
            raise RuntimeError("Layout or nt_map not found.")
        labeled_full = labeled_full.decode() if isinstance(labeled_full, bytes) else labeled_full
        nt_map = ast.literal_eval(nt_map_raw.decode() if isinstance(nt_map_raw, bytes) else nt_map_raw)

        subset = _subset_layout_keep_neighbors(labeled_full, t_ids)

        system = system_prompt(target_lang)
        base_url = settings.openai_base_url.rstrip('/') + '/'
        headers = {}

        with httpx.Client(base_url=base_url, headers=headers, timeout=180) as client:
            try:
                out = _post_chat(client, {
                    "model": self.model_id,
                    "messages": [{"role":"system","content":system},
                                 {"role":"user","content":subset}],
                    "temperature": 0.0, "top_p": 0.9
                })
                out = _unwrap_fence(out)

                mapping = {}
                for m in T_TAG.finditer(out):
                    mapping[str(int(m.group(1)))] = m.group(2)

                labeled_out_full = _apply_mapping_to_full(labeled_full, mapping, t_ids)
                final = finalize(labeled_full, labeled_out_full, nt_map)
                
                if final.strip() == finalize(labeled_full, labeled_full, nt_map).strip():
                    raise ValueError("Unchanged")
                return {"doc_id": primary_doc, "output": final, "used_t_ids": sorted(list(t_ids)), "mode":"tags"}
            except Exception:
                
                pairs = {str(tid): txt for tid, txt in extract_T_segments(subset) if tid in t_ids and txt}
                out_json = _post_chat(client, {
                    "model": self.model_id,
                    "messages":[
                        {"role":"system","content":"You output only strict JSON."},
                        {"role":"user","content": json_prompt(target_lang) + "\nInput: " + json.dumps(pairs, ensure_ascii=False)}
                    ],
                    "temperature": 0.0, "top_p": 0.9
                })
                out_json = _unwrap_fence(out_json)
                try:
                    mapping = _relaxed_json_parse(out_json)
                except Exception as e:
                    print("[JSON-PARSE][RAW first 600]:", (out_json or "")[:600])
                    raise
                labeled_out_full = _apply_mapping_to_full(labeled_full, mapping, t_ids)
                final = finalize(labeled_full, labeled_out_full, nt_map)
                return {"doc_id": primary_doc, "output": final, "used_t_ids": sorted(list(t_ids)), "mode":"json-fallback"}

    def translate_full_doc(self, doc_id: str, target_lang: str | None = None):
        target_lang = _normalize_lang(target_lang or settings.target_lang)

        labeled_full = self.kv.hget(f"layout:{doc_id}", "labeled")
        nt_map_raw   = self.kv.get(f"ntmap:{doc_id}")
        if labeled_full is None or nt_map_raw is None:
            raise RuntimeError("Layout or nt_map not found.")
        labeled_full = labeled_full.decode() if isinstance(labeled_full, bytes) else labeled_full
        nt_map = ast.literal_eval(nt_map_raw.decode() if isinstance(nt_map_raw, bytes) else nt_map_raw)

        t_pairs = extract_T_segments(labeled_full)
        t_ids   = {tid for tid, txt in t_pairs if txt}
        if not t_ids:
            final = finalize(labeled_full, labeled_full, nt_map)
            return {"doc_id": doc_id, "output": final, "used_t_ids": []}

        pairs = {str(tid): txt for tid, txt in t_pairs if tid in t_ids}

        base_url = settings.openai_base_url.rstrip('/') + '/'
        headers = {}
        with httpx.Client(base_url=base_url, headers=headers, timeout=None) as client:
            out_json = _post_chat(client, {
                "model": self.model_id,
                "messages":[
                    {"role":"system","content":"You output only strict JSON."},
                    {"role":"user","content": json_prompt(target_lang) + "\nInput: " + json.dumps(pairs, ensure_ascii=False)}
                ],
                "temperature": 0.0, "top_p": 0.9
            })
        out_json = _unwrap_fence(out_json)
        try:
            mapping = _relaxed_json_parse(out_json)
        except Exception as e:
            print("[JSON-PARSE][RAW first 600]:", (out_json or "")[:600])
            raise

        labeled_out_full = _apply_mapping_to_full(labeled_full, mapping, t_ids)
        final = finalize(labeled_full, labeled_out_full, nt_map)
        return {"doc_id": doc_id, "output": final, "used_t_ids": sorted(list(map(int, t_ids))), "mode": "full-json-batched"}
