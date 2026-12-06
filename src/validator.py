"""Check that generated citations belong to this retrieval result."""
from __future__ import annotations

import re
from dataclasses import replace
from src.generator import Answer, NO_GUIDANCE, _chunk_dict


def validate(ans: Answer, chunks) -> Answer:
    allowed = {_chunk_dict(c)["chunk_id"] for c in chunks}
    cited = set(ans.cited_ids)
    markers = set(re.findall(r"\[([^\[\]\n]+)\]", ans.text))
    valid = (ans.grounded and bool(ans.text.strip()) and bool(cited)
             and cited <= allowed and markers == cited)
    if not valid:
        return replace(ans, text=NO_GUIDANCE, cited_ids=[], grounded=False)
    return ans
