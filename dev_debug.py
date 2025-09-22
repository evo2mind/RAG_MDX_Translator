from app.utils_labeler import label_document, assert_tag_parity, reassemble

txt = """---
title: "Guide"
---
Use `npm install` then see https://example.com

```js
console.log("Hello");

Hello world!
"""

labeled, nt_map = label_document(txt)
out = labeled.replace("Hello world!", "Halo dunia!")
try:
    assert_tag_parity(labeled, out)
    print("parity: ok")
except Exception as e:
    print("parity: FAIL", e)

final = reassemble(out, nt_map)
print("FINAL---\n" + final + "\n---END")
print("contains console.log:", "console.log" in final)
print("contains Halo dunia!:", "Halo dunia!" in final)
print("contains https://example.com\\n:", "https://example.com\n" in final)
