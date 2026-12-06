"""Add numeric move records to a scratch copy of the pinned Hanabi server."""
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
text = source.read_text()
fields = {
    "pleaseDiscard": ("discard", "index", "-1"),
    "pleasePlay": ("play", "index", "-1"),
    "pleaseGiveColorHint": ("color", "to", "int(color)"),
    "pleaseGiveValueHint": ("rank", "to", "int(value) - 1"),
}
needle = "    movesFromActivePlayer_ = 1;"
for method, (kind, first, second) in fields.items():
    start = text.index(f"void Server::{method}(")
    end = text.index("\n}", start)
    body = text[start:end]
    assert body.count(needle) == 1
    event = (
        f'    if (log_) (*log_) << "@move " << activePlayer_ << " {kind} "'
        f" << ({first}) << ' ' << ({second})"
        " << ' ' << currentScore() << ' ' << hintStonesRemaining_"
        " << ' ' << mulligansRemaining_ << ' ' << deck_.size() << '\\n';\n"
    )
    text = text[:start] + body.replace(needle, event + needle) + text[end:]
destination.write_text(text)
