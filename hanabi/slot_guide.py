"""Translate a shared-code checkpoint's public signals into browser card numbers."""

from .protocol import _decode, _discard_target, _history


def _instruction(kind, slots):
    verb = "keep" if kind == "save" else kind
    if len(slots) == 1:
        return f"{verb} card {slots[0] + 1}"
    numbers = [str(i + 1) for i in slots]
    group = ", ".join(numbers[:-1]) + " and " + numbers[-1]
    order = " in that order" if kind == "play" else ""
    return f"{verb} cards {group}{order}"


def slot_guide(view, *, code):
    """Use the same pre-move slot widths, turn and marks as the frozen interpreter."""
    if view["over"]:
        return {"previews": {}, "incoming": None}
    previews = {}
    turn, seat = view["turn"], view["seat"]
    partner = view["partner"]
    width = len(partner)
    heights = view["fireworks"]
    own_marks = _history(view, code)[seat] if code.discard_signal else None
    for move in view["legal"]:
        if move["type"] == "hint":
            kind, value = move["kind"], move["value"]
            touched = tuple(i for i, c in enumerate(partner) if c[kind] == value)
            meaning, slots = _decode(code, move, touched, width, turn, heights)
            previews[f"{kind}:{value}"] = _instruction(meaning, slots)
        elif own_marks is not None and move["type"] == "discard":
            target = _discard_target(code, move["index"], own_marks, width, turn)
            if target is not None:
                previews[f"discard:{move['index']}"] = _instruction("play", (target,))

    incoming = None
    history = view["history"]
    if history and history[-1]["player"] != seat:
        event = history[-1]
        width = len(view["hand"])
        # A hint or a discard leaves the recipient's width and stacks unchanged.
        if event["type"] == "hint":
            meaning, slots = _decode(code, event, event["matched"], width, turn - 1, heights)
            incoming = _instruction(meaning, slots)
        elif code.discard_signal and event["type"] == "discard":
            previous = _history({**view, "history": history[:-1]}, code)[event["player"]]
            target = _discard_target(code, event["index"], previous, width, turn - 1)
            if target is not None:
                incoming = _instruction("play", (target,))
    return {"previews": previews, "incoming": incoming}
