"""
Loss masks for SFT that leave the training data unchanged.

calc-mask: in MetaMathQA answers, the results of written-out calculations ("48 + 24 = 72") are excluded from the
loss. The tokens stay in the input, so the model still reads them; it is only never trained to produce a computed
number from its own head. GSM8K is the one source where a calculator call (<|python_start|>) follows "= ", so at
that position the training signal then comes from GSM8K alone. The question it tests: does the model then use the
calculator in MetaMathQA-style reasoning, which matters for the arithmetic subset?
"""

import re

_NUM = r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?"
_OP = r"(?:[-+*/×÷x]|times|plus|minus|divided by|multiplied by)"
_TERM = rf"\(?\s*{_NUM}\s*\)?"
# a written-out calculation: numbers joined by at least one operator, ending right before an "="
_EXPR_BEFORE_EQUALS = re.compile(rf"{_TERM}(?:\s*{_OP}\s*{_TERM})+\s*$")
# "=" then the result: an optional $ (kept in the loss) and the number (masked)
_RESULT_AFTER_EQUALS = re.compile(r"=\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
_LOOKBACK = 120  # characters before an "=" searched for the calculation


def is_metamath_answer(conversation):
    """MetaMathQA answers are plain strings ending with 'The answer is: ...' (tasks/metamath.py)."""
    last = conversation["messages"][-1]
    return last["role"] == "assistant" and isinstance(last["content"], str) and "The answer is:" in last["content"]


def calc_result_spans(text):
    """Character spans of the results of written-out calculations in text."""
    spans = []
    for m in _RESULT_AFTER_EQUALS.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK):m.start()]
        if _EXPR_BEFORE_EQUALS.search(before):
            spans.append(m.span(1))
    return spans


def token_strings(tokenizer):
    """The text of every token id on its own (for mapping character spans back to tokens)."""
    strings = []
    for i in range(tokenizer.get_vocab_size()):
        try:
            strings.append(tokenizer.decode([i]))
        except Exception:
            strings.append("")
    return strings


def mask_calc_results(conversation, ids, mask, tok_strs):
    """Return (mask, results, tokens): mask with the calculation results of a MetaMathQA answer set to 0, and how
    many results and tokens were masked. Other conversations are returned unchanged. Only supervised tokens
    (mask 1) can be masked, so prompts and special tokens are never touched."""
    if not is_metamath_answer(conversation):
        return mask, 0, 0
    starts, pieces, pos = [], [], 0
    for t in ids:
        starts.append(pos)
        s = tok_strs[t] if 0 <= t < len(tok_strs) else ""
        pieces.append(s)
        pos += len(s)
    text = "".join(pieces)
    spans = calc_result_spans(text)
    if not spans:
        return mask, 0, 0
    new_mask = list(mask)
    masked = 0
    j = 0
    for k, start in enumerate(starts):
        end = start + len(pieces[k])
        while j < len(spans) and spans[j][1] <= start:
            j += 1
        if j < len(spans) and start < spans[j][1] and end > spans[j][0] and new_mask[k] == 1:
            new_mask[k] = 0
            masked += 1
    return new_mask, len(spans), masked


def show_masked(ids, old_mask, new_mask, tok_strs, limit=600):
    """The supervised text of a conversation with the newly masked tokens in [brackets], for the log."""
    out = []
    for t, a, b in zip(ids, old_mask, new_mask):
        if a == 1:
            s = tok_strs[t]
            out.append(f"[{s}]" if b == 0 else s)
    return "".join(out)[:limit].replace("\n", " / ")
