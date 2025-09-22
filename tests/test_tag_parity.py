from app.utils_labeler import label_document, assert_tag_parity, reassemble

def test_parity_roundtrip():
    txt = """---
title: "Guide"
---
Use `npm install` then see https://example.com

```js
console.log("Hello");

Hello world!
"""

labeled, nt_map = label_document(txt)
# simulasi output model: hanya ubah isi T terakhir
out = labeled.replace("Hello world!", "Halo dunia!")
assert_tag_parity(labeled, out)
final = reassemble(out, nt_map)
assert "Halo dunia!" in final
assert "console.log" in final
assert "https://example.com" in final