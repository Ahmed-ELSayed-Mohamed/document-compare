"""
diff_service.py — Text comparison logic.

Uses difflib.SequenceMatcher on normalised line sequences, then maps every
opcode back to the original (readable) lines for the response payload.
"""

import difflib
import logging
import re
from typing import Any, Dict, List

from text_utils import normalize_for_comparison, split_into_sections

logger = logging.getLogger(__name__)

# Regex that matches any digit sequence — used to flag numeric-value changes
_NUMBER_RE = re.compile(r"\d[\d,.]* ")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _numbers_changed(old: str, new: str) -> bool:
    """Return True when the two lines differ only (or primarily) in numeric values."""
    old_nums = _NUMBER_RE.findall(old)
    new_nums = _NUMBER_RE.findall(new)
    return bool(old_nums or new_nums) and old_nums != new_nums


def _build_difference(
    diff_type: str,
    section_label: str,
    old_value: str,
    new_value: str,
) -> Dict[str, str]:
    entry: Dict[str, str] = {
        "type": diff_type,
        "section": section_label,
        "old_value": old_value,
        "new_value": new_value,
    }
    # Annotate numeric changes so consumers can highlight them specially
    if diff_type == "modified" and _numbers_changed(old_value, new_value):
        entry["type"] = "modified (numeric)"
    return entry


def _generate_summary(
    differences: List[Dict[str, str]],
    total1: int,
    total2: int,
) -> str:
    if not differences:
        return (
            f"Documents are identical. "
            f"Both contain {total1} comparable section(s)."
        )

    counts: Dict[str, int] = {}
    for d in differences:
        base_type = d["type"].split()[0]  # strip "(numeric)" annotation
        counts[base_type] = counts.get(base_type, 0) + 1

    parts = [f"{v} {k}" for k, v in counts.items()]
    return (
        f"Found {len(differences)} difference(s): {', '.join(parts)}. "
        f"Document 1 has {total1} section(s), Document 2 has {total2} section(s)."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compare_texts(text1: str, text2: str) -> Dict[str, Any]:
    """
    Compare two OCR-extracted strings and return a structured diff.

    Args:
        text1: Text from the first (reference) document.
        text2: Text from the second (revised) document.

    Returns:
        {
            "differences": [...],   # list of difference dicts
            "summary": "..."        # human-readable summary
        }
    """
    sections1 = split_into_sections(text1)
    sections2 = split_into_sections(text2)

    if not sections1 and not sections2:
        return {"differences": [], "summary": "Both documents appear to be blank."}

    # Build normalised sequences for the matcher
    norm1 = [normalize_for_comparison(s) for s in sections1]
    norm2 = [normalize_for_comparison(s) for s in sections2]

    matcher = difflib.SequenceMatcher(None, norm1, norm2, autojunk=False)
    differences: List[Dict[str, str]] = []

    for opcode, i1, i2, j1, j2 in matcher.get_opcodes():
        if opcode == "equal":
            continue

        if opcode == "replace":
            # Pair old/new lines; overflow becomes pure add/remove
            old_block = sections1[i1:i2]
            new_block = sections2[j1:j2]
            for k in range(max(len(old_block), len(new_block))):
                old_val = old_block[k] if k < len(old_block) else ""
                new_val = new_block[k] if k < len(new_block) else ""

                if old_val and not new_val:
                    differences.append(
                        _build_difference("removed", f"Line {i1 + k + 1}", old_val, "")
                    )
                elif not old_val and new_val:
                    differences.append(
                        _build_difference("added", f"Line {j1 + k + 1}", "", new_val)
                    )
                else:
                    differences.append(
                        _build_difference(
                            "modified",
                            f"Doc1 line {i1 + k + 1} → Doc2 line {j1 + k + 1}",
                            old_val,
                            new_val,
                        )
                    )

        elif opcode == "delete":
            for k, line in enumerate(sections1[i1:i2]):
                differences.append(
                    _build_difference("removed", f"Line {i1 + k + 1}", line, "")
                )

        elif opcode == "insert":
            for k, line in enumerate(sections2[j1:j2]):
                differences.append(
                    _build_difference("added", f"Line {j1 + k + 1}", "", line)
                )

    summary = _generate_summary(differences, len(sections1), len(sections2))
    logger.info(summary)

    return {"differences": differences, "summary": summary}
