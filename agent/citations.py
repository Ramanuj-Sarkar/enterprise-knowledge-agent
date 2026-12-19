"""Post-generation checks on the [n] citations in an answer."""

import re

_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_VERDICT_LINE = re.compile(r"\[(\d+)\]\s*:?\s*(UNSUPPORTED|SUPPORTED)", re.IGNORECASE)


def extract_citations(answer: str) -> list[int]:
    """Distinct citation numbers in order of first appearance; handles [1] and [1, 2]."""
    seen: list[int] = []
    for group in _CITATION_GROUP.findall(answer):
        for num in group.split(","):
            n = int(num)
            if n not in seen:
                seen.append(n)
    return seen


def split_by_existence(cited: list[int], n_contexts: int) -> tuple[list[int], list[int]]:
    """(valid, nonexistent): a citation is valid if it points at one of the 1..n passages."""
    valid = [n for n in cited if 1 <= n <= n_contexts]
    return valid, [n for n in cited if n not in valid]


def parse_support_verdicts(text: str) -> dict[int, bool]:
    return {int(n): v.upper() == "SUPPORTED" for n, v in _VERDICT_LINE.findall(text)}
