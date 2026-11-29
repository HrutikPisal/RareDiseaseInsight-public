"""Display synonym dedupe for seed + Chroma merge."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.seed_loader import merge_seed_display_synonyms, normalize_synonym_list


def test_normalize_case_dedupe():
    out = normalize_synonym_list(
        ["hepatolenticular Degeneration", "hepatolenticular degeneration", "WD"]
    )
    assert len(out) == 2
    assert out[0] == "hepatolenticular Degeneration"


def test_merge_wilson_chroma_pipe_delimited():
    chroma = (
        "WD | Westphal pseudosclerosis | hepatolenticular Degeneration | "
        "hepatolenticular degeneration | Wilson's disease"
    )
    merged = merge_seed_display_synonyms("Wilson disease", chroma)
    low = merged.lower()
    assert "wilson disease" not in low
    assert low.count("hepatolenticular degeneration") == 1
    assert " | " not in merged


if __name__ == "__main__":
    test_normalize_case_dedupe()
    test_merge_wilson_chroma_pipe_delimited()
    print("seed synonym display tests ok")
