import re
import json
from typing import Dict

# Regex untuk mendeteksi tag [[T:id]]...[[/T]]
T_TAG = re.compile(r'\[\[T:(\d+)\]\](.*?)\[\[/T\]\]', re.S)

def _plaintext_extract(s: str) -> str:
    """
    Heuristics for extracting clean translated text from a model string that is "noisy".
    - If there is a JSON-like object, take the first string value (priority: text, translation, answer).
    - If it contains HTML/JSX patterns, strip tags and take the textual content.
    - Otherwise: strip leading/trailing quotes and whitespace.
    """
    if s is None:
        return ""

    s0 = s.strip()

    try:
        normalized = s0.replace("'", '"')
        start = normalized.find("{")
        end = normalized.rfind("}")
        if start != -1 and end != -1 and end > start:
            jl = normalized[start:end+1]
            obj = json.loads(jl)
            if isinstance(obj, dict):
                for k in ("text","translation","answer","content","out"):
                    if k in obj and isinstance(obj[k], str) and obj[k].strip():
                        return obj[k].strip()
                for v in obj.values():
                    if isinstance(v, str) and v.strip():
                        return v.strip()
    except Exception:
        pass

    m_j = re.search(r'(.*?)\bexplain\b[:\s]', s0, flags=re.I|re.S)
    if m_j:
        cand = m_j.group(1).strip()
        if cand:
            return cand

    text_no_tags = re.sub(r'<[^>]+>', '', s0)
    text_no_tags = re.sub(r'/>\s*', '', text_no_tags)

    text_no_tags = re.sub(r'```.*?```', '', text_no_tags, flags=re.S)

    if re.fullmatch(r'[-\d\s]+', text_no_tags.strip()):
        return ""

    cleaned = text_no_tags.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1].strip()

    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

    return cleaned

def sanitize_mapping(raw_mapping: Dict[str, str]) -> Dict[str, str]:
    """
    raw_mapping: dict where values might be messy model output.
    Return: dict with cleaned translations (empty string if no translation)
    """
    out = {}
    for k, v in raw_mapping.items():
        if v is None:
            out[k] = ""
            continue
        # If v is not a string (number etc), convert to str
        if not isinstance(v, str):
            v = str(v)
        cleaned = _plaintext_extract(v)
        out[k] = cleaned
    return out

def _apply_mapping_to_labeled(labeled_full: str, mapping: Dict[str, str], allowed_t_ids: set) -> str:
    """
    Replace only T tags whose id in allowed_t_ids and mapping contains non-empty translation.
    Keep everything else unchanged.
    """
    def repl(m):
        tid = int(m.group(1))
        body = m.group(2)
        key = str(tid)
        if tid in allowed_t_ids and mapping.get(key):
            # preserve surrounding whitespace/newlines of original body if needed:
            # but mapping may contain own newlines; simply replace body
            return f"[[T:{tid}]]{mapping[key]}[[/T]]"
        # otherwise keep original raw
        return m.group(0)
    return T_TAG.sub(repl, labeled_full)

# If you already have reassemble and nt_map logic in your codebase, use that.
# Otherwise a simple reassemble that expands NT placeholders (if nt_map provided) and strips wrappers:
def simple_reassemble(labeled_with_nts: str, nt_map: Dict[int, Dict]) -> str:
    """
    nt_map: {nid: {'type':..., 'raw': original_raw}}
    Replace [[NT:nid:type]]...[[/NT]] with nt_map[nid]['raw'] if present.
    Then remove [[T:id]] / [[/T]] wrappers.
    """
    # replace NT occurrences
    def replace_nt(m):
        nid = int(m.group(1))
        if nt_map and nid in nt_map:
            return nt_map[nid]['raw']
        return m.group(0)  # fallback keep as-is

    labeled_with_nts = re.sub(r'\[\[NT:(\d+):[a-z]+\]\].*?\[\[/NT\]\]', replace_nt, labeled_with_nts, flags=re.S)
    # strip T wrappers
    final = re.sub(r'\[\[T:(\d+)\]\]', '', labeled_with_nts)
    final = re.sub(r'\[\[/T\]\]', '', final)
    # also remove any leftover NT wrappers if any
    final = re.sub(r'\[\[NT:\d+:[a-z]+\]\]|\[\[/NT\]\]', '', final)
    return final

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Simulasi raw mapping 
    raw = {
        "4": "\n\nMari uji apa yang Anda pelajari di bab ini!\n\n### 1. Manakah ...\n\n",
        "6": "\n\n### 2. Bagian mana ...\n\n",
        "8": "-100",
        "10": " untuk memberi label token khusus.\",\n\t\t\tjelaskan: \"Itu tidak khusus untuk klasifikasi token — kita selalu menggunakan ",
        "12": "-100",
        "14": " sebagai label untuk token yang ingin diabaikan dalam loss.\"\n\t\t},\n\t\t{\n\t\t\ttext: \"Kita harus memastikan ...",
        # ... truncated for example
    }

    cleaned = sanitize_mapping(raw)
    print("CLEANED mapping (samples):")
    for k in sorted(cleaned.keys()):
        print(k, "=>", repr(cleaned[k])[:160])

    # Suppose you have labeled_full and nt_map loaded from your Redis/DB:
    labeled_full = """[[T:4]]...original...[[/T]][[NT:5:codeblock]]```bash\nnpm run dev\n```[[/NT]][[T:6]]...[[/T]]"""
    nt_map = {5: {"type": "codeblock", "raw": "```bash\nnpm run dev\n```"}}

    # choose allowed ids to replace (from retrieval hits or full-doc)
    allowed = {4,6}
    labeled_replaced = _apply_mapping_to_labeled(labeled_full, cleaned, allowed)
    final_text = simple_reassemble(labeled_replaced, nt_map)
    print("\nFINAL TEXT:\n", final_text)
