from .utils_labeler import reassemble, assert_tag_parity

def finalize(input_labeled: str, output_labeled: str, nt_map: dict) -> str:
    try:
        assert_tag_parity(input_labeled, output_labeled)
        return reassemble(output_labeled, nt_map)
    except Exception:
        return reassemble(input_labeled, nt_map)
