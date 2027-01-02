"""Wikipedia texts (CC-BY-SA-4.0) for x86 rows that have no vendor or Clang text."""

from __future__ import annotations

import json
from pathlib import Path

from simdref.models import InstructionRecord

TABLE = Path(__file__).with_name("wikipedia_x86.json")
URL = "https://en.wikipedia.org/w/index.php?oldid="


def apply_wikipedia_docs(instructions: list[InstructionRecord]) -> int:
    """Call this last: a row that already has a description keeps it."""
    rows = json.loads(TABLE.read_text(encoding="utf-8"))["rows"]
    by_name = {row["mnemonic"]: row for row in rows}
    filled = 0
    for record in instructions:
        if record.architecture != "x86" or record.description:
            continue
        # "REPE XSHA1" is the row "XSHA1".
        row = by_name.get(record.mnemonic.split()[-1])
        if row is None:
            continue
        article = row["article"]
        record.description["Description"] = (
            f'From the Wikipedia article "{article}" (CC-BY-SA-4.0), {URL}{row["revision"]} . '
            f"This is not text of the processor vendor.\n{row['text']}"
        )
        if row["operation"]:
            record.description["Operation"] = row["operation"]
        record.pdf_refs.append(
            {
                "source_id": "wikipedia",
                "label": f"Wikipedia: {article} (CC-BY-SA-4.0)",
                "url": f"{URL}{row['revision']}",
            }
        )
        filled += 1
    return filled
