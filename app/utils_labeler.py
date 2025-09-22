import re
from itertools import count

def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")

FENCED = re.compile(
    r'(?ms)^[ \t]*```[^\n]*\n.*?(?:\n```[ \t]*$|\n```[ \t]*\n)',
    re.M
)
FRONTMATTER = re.compile(r'(?ms)\A---\n.*?\n---[ \t]*\n?')
INLINECODE = re.compile(r'`[^`\n]+`')
HTMLTAG    = re.compile(r'</?[\w:-]+(?:\s+[^>]*?)?>')
TEMPLATE   = re.compile(r'\{\{[^}]+\}\}|\$\{[^}]+\}|%%[^%]+%%|<<[^>]+>>')
URLPATHHASH= re.compile(r'\bhttps?://\S+|\b[\w.-]+@[\w.-]+\.\w+\b|(?<!\w)/(?:[\w.-]+/)*[\w.-]+|(?<!\w)[a-f0-9]{7,40}(?!\w)')

NT_PATTERNS = [
    (FENCED,       'codeblock'),
    (FRONTMATTER,  'frontmatter'),
    (INLINECODE,   'inlinecode'),
    (HTMLTAG,      'htmltag'),
    (TEMPLATE,     'template'),
    (URLPATHHASH,  'urlpathhash'),
]

# ---------- Tag [[T]] dan [[NT]] ----------
T_RE  = re.compile(r'\[\[T:(\d+)\]\](.*?)\[\[/T\]\]', re.S)
NT_RE = re.compile(r'\[\[NT:(?P<id>\d+):[a-z]+\]\].*?\[\[/NT\]\]', re.S)

def label_document(text: str):
    """
    Wrap the translatable parts with [[T:id]]...[[/T]] and the non-translatable parts with [[NT:id:type]]...[[/NT]].
    Return (labeled_text, nt_map).
    """
    text = _normalize(text)

    spans = []
    taken = [False] * (len(text) + 1)
    for pat, kind in NT_PATTERNS:
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            if any(taken[s:e]):
                continue
            spans.append((s, e, kind))
            for i in range(s, e):
                taken[i] = True
    spans.sort()

    out, nt_map, cursor = [], {}, 0
    idgen = count(1)
    for s, e, kind in spans:
        if cursor < s:
            tid = next(idgen)
            out.append(f"[[T:{tid}]]{text[cursor:s]}[[/T]]")
        nid = next(idgen)
        raw = text[s:e]
        nt_map[nid] = {'type': kind, 'raw': raw}
        out.append(f"[[NT:{nid}:{kind}]]{raw}[[/NT]]")
        cursor = e

    if cursor < len(text):
        tid = next(idgen)
        out.append(f"[[T:{tid}]]{text[cursor:]}[[/T]]")

    return "".join(out), nt_map

def reassemble(translated: str, nt_map: dict):
    """
    Restore all [[NT]] to their raw form from nt_map, then remove the [[T]]/[[NT]] wrappers.
    """
    def replace_nt(m):
        nid = int(m.group('id'))
        return nt_map[nid]['raw']

    # Kembalikan NT
    translated = NT_RE.sub(replace_nt, translated)

    # Hapus wrapper
    translated = re.sub(r'\[\[/?T:?\d*\]\]', '', translated)
    translated = re.sub(r'\[\[NT:\d+:[a-z]+\]\]|\[\[/NT\]\]', '', translated)

    return translated

def assert_tag_parity(inp: str, out: str):
    """
    Ensure the number of opening/closing [[T]] and [[NT]] tags is identical between input and output.
    Raise a ValueError if they differ.
    """
    def tags(s):
        t_open = len(re.findall(r'\[\[T:\d+\]\]', s))
        t_close = len(re.findall(r'\[\[/T\]\]', s))
        nt_open = len(re.findall(r'\[\[NT:\d+:[a-z]+\]\]', s))
        nt_close = len(re.findall(r'\[\[/NT\]\]', s))
        return (t_open, t_close, nt_open, nt_close)

    if tags(inp) != tags(out):
        raise ValueError("Tag parity mismatch between input and output.")

def extract_T_segments(labeled: str):
    """
    Return a list [(tid:int, content:str), ...] for all [[T]] in the labeled text.
    """
    return [(int(m.group(1)), m.group(2)) for m in T_RE.finditer(labeled)]
