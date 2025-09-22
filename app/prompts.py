def system_prompt(target_lang: str) -> str:
    return (
        "You are a precise technical translator.\n"
        f"Translate ONLY the content inside [[T:id]]...[[/T]] into {target_lang}.\n"
        "NEVER modify, move, add, or remove ANY tag: [[T:id]], [[/T]], [[NT:id:type]], [[/NT]].\n"
        "Keep everything outside [[T]] EXACTLY unchanged (including whitespace and newlines).\n"
        "Output MUST preserve the exact order and count of all tags.\n"
        "Do NOT add code fences or backticks. Output plain text only."
    )

def json_prompt(target_lang: str) -> str:
    return (
        f"Translate each segment value to {target_lang}. "
        "Always output the target language, never copy the source. "
        "Return ONLY a valid JSON object with string keys and string values. "
        'Example: {"1":"Halo","2":"Selamat pagi"} '
        "No code fences, no comments, no explanations, no prefixes/suffixes."
    )

def build_user_payload(labeled_subset: str) -> str:
    return labeled_subset
