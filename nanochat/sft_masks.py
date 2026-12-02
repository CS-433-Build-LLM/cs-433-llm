"""
Loss masks for SFT that leave the training data unchanged: the model still reads every token, but some tokens of the
math answers do not count in the loss, so it is never trained to produce them.

Why: MetaMathQA's answers work out calculations in plain text ("48 + 24 = 72"). The model copies that habit and makes
up a result instead of calling the calculator, which only GSM8K's answers do ("48+24 = <|python_start|>48+24..."). With
the results left out of the loss, GSM8K's calculator calls are the only thing trained after "= ".

--calc-mask levels (each includes the one before):
  1  MetaMathQA: the result right after a calculation of numbers ("48 + 24 = 72": 72).
  2  Also calculations with words between the numbers ("10 lilacs + 30 roses = 40 flowers": 40), GSM8K's raw
     annotations, which some MetaMathQA answers contain as plain text ("<<48+24=72>>72": all of it), and the results in
     the other answers without code: GSM8K's few without a calculator call, and SmolTalk's. At level 1 the model
     learned to write "<<48+24=" and then had no result.
  3  Also every other number of a MetaMathQA answer that is neither in the question nor earlier in the answer, unless
     it is part of a calculation ("which is equal to 72": 72, but "half of them, 10 / 2": the 2 still counts).
--open-mask: the first sentence of the MetaMathQA answers that start by naming an unknown ("Let's call the number x"),
  and of all its backward problems ("what is the value of unknown variable x?"). The models start plain questions like
  "What is 90 times 37?" that way, and then solve for the wrong thing.
"""

import re
from bisect import bisect_right
from itertools import accumulate

_NUM = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
# "=" then the result: an optional $ (kept in the loss) and the number (masked)
_RESULT = re.compile(rf"=\s*\$?\s*(-?{_NUM})")
_LOOKBACK = 120  # characters before an "=" searched for the calculation

# level 1: two numbers joined by an operator, right before the "=" (matched without the spaces, in linear time)
_NUM1 = r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?"
_NUMBERS_ONLY = re.compile(rf"{_NUM1}\)?(?:[-+*/×÷x]|times|plus|minus|dividedby|multipliedby)\(?{_NUM1}\)?$")
_SPACES = re.compile(r"(?<!\d) | (?!\d)")  # all but a space between two digits (after joining the words with one)

# level 2: a digit and an operator between the last break and the "=", but no variable
_BREAK = re.compile(r"[\n=]|[.!?:;](?=\s)|\|>|>>")
_TIMES_X = re.compile(r"(?<=[\d)%])\s*[xX]\s*(?=[$\d(])")
_OPERATOR = re.compile(r"[+*/×÷·]|\s[-–−]\s|[\d%)]\s*[-–−]\s*[$(]?\d|%\s*of\b|\b(?:times|plus|minus|divided by|"
                       r"multiplied by|half|twice|double|triple|third|quarter)\b", re.IGNORECASE)
_VARIABLE = re.compile(r"(?<![A-Za-z'])[b-hj-zB-HJ-Z](?![A-Za-z'])")
_ANNOTATION = re.compile(rf"<<[^<>\n]{{1,100}}>>?(?:\$?-?{_NUM})?|<<")

# level 3: numbers in a clause with an operator are part of a calculation; they and everyday constants still count
_ANY_NUMBER = re.compile(_NUM)
_CLAUSE_BREAK = re.compile(r"[\n=;]|,(?!\d)|[.!?:](?=\s)|\b(?:is|are|was|were|be|equals?|gives?|gets?|makes?|leaves?|"
                           r"means|has|have|had)\b")
_LIST_NUMBER = re.compile(r"(?:^|\n)\s*(?:step\s*)?$", re.IGNORECASE)
_CONSTANTS = {0, 1, 2, 3, 4, 7, 10, 12, 24, 30, 52, 60, 100, 365, 1000}

# --open-mask
_FIRST_SENTENCE = re.compile(r"\s*[^\n]*?(?:[.!?:](?=\s|$)|(?=\n)|$)")
_ALGEBRA_OPENING = re.compile(r"\s*(?:let(?:'s|’s| us)?\s+(?:assume|call|represent|denote|say|suppose|define|set|use|the\b|"
                              r"[a-z]\b)|assume\b|suppose\b|we can (?:set up|write|represent)|to solve this problem, we "
                              r"need to determine the value)", re.IGNORECASE)

KINDS = ("results after =", "raw annotations", "other new numbers", "openings")  # what adjust_mask counts


def is_metamath_answer(conversation):
    """MetaMathQA answers are plain strings ending with 'The answer is: ...' (tasks/metamath.py)."""
    last = conversation["messages"][-1]
    return last["role"] == "assistant" and isinstance(last["content"], str) and "The answer is:" in last["content"]


def is_gsm8k_answer(conversation):
    """GSM8K answers are lists of parts, with the calculator calls as parts of their own (tasks/gsm8k.py)."""
    last = conversation["messages"][-1]
    return last["role"] == "assistant" and isinstance(last["content"], list)


def is_text_answer(conversation):
    """Answers in plain text, without a code block: MetaMathQA's and SmolTalk's (not TinyGSM's, MBPP's, Magicoder's)."""
    last = conversation["messages"][-1]
    return last["role"] == "assistant" and isinstance(last["content"], str) and "```" not in last["content"]


def is_calculation(left):
    """Does the text left of an "=" compute something from numbers alone (words and units allowed, no variables)?"""
    start = 0
    for m in _BREAK.finditer(left):
        start = m.end()
    left = _TIMES_X.sub(" * ", left[start:])
    return any(c.isdigit() for c in left) and bool(_OPERATOR.search(left)) and not _VARIABLE.search(left)


def calc_result_spans(text, level=1):
    """Character spans of the results of written-out calculations in an answer."""
    spans = []
    for m in _RESULT.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK):m.start()]
        if _NUMBERS_ONLY.search(_SPACES.sub("", " ".join(before.split()))) or (level >= 2 and is_calculation(before)):
            spans.append(m.span(1))
    return spans


def new_number_spans(text, question, masked):
    """Spans of the numbers of an answer that appear neither in the question nor earlier in the answer, outside
    calculations. masked: the spans already left out of the loss (they count as read from there on)."""
    value = lambda number: float(number.replace(",", ""))
    seen = {value(n) for n in _ANY_NUMBER.findall(question)}
    starts = [0] + [m.end() for m in _CLAUSE_BREAK.finditer(text)]
    spans = []
    for m in _ANY_NUMBER.finditer(text):
        v = value(m.group())
        if v not in seen and v not in _CONSTANTS and not any(a < m.end() and m.start() < b for a, b in masked):
            c = bisect_right(starts, m.start())
            clause = text[starts[c - 1]:starts[c] if c < len(starts) else len(text)]
            list_number = _LIST_NUMBER.search(text[max(0, m.start() - 20):m.start()]) and text[m.end():m.end() + 1] in (".", ")", ":")
            if not list_number and not _OPERATOR.search(_TIMES_X.sub(" * ", clause)):
                spans.append(m.span())
        seen.add(v)
    return spans


def opening_span(text, question):
    """The first sentence of an answer that starts by naming an unknown, or of a backward problem. None otherwise."""
    first = _FIRST_SENTENCE.match(text).group()
    if "unknown variable" in question.lower() or _ALGEBRA_OPENING.match(first):
        return (0, min(len(first), 300))
    return None


def token_strings(tokenizer):
    """The text of every token id on its own (for mapping character spans back to tokens)."""
    strings = []
    for i in range(tokenizer.get_vocab_size()):
        try:
            strings.append(tokenizer.decode([i]))
        except Exception:
            strings.append("")
    return strings


def adjust_mask(conversation, ids, mask, tok_strs, level=0, open_mask=False):
    """Return (mask, counts): the loss mask of a rendered conversation with the tokens chosen by level and open_mask
    set to 0, and how many places of each of KINDS that was, then how many tokens. Answers with code are returned
    unchanged. Only supervised tokens (mask 1) can be masked, so prompts and calculator outputs are never touched."""
    counts = [0] * (len(KINDS) + 1)
    metamath = is_metamath_answer(conversation)
    other = level >= 2 and (is_gsm8k_answer(conversation) or is_text_answer(conversation))
    if not (metamath or other) or 1 not in mask:
        return mask, counts
    first = mask.index(1)
    pieces = [tok_strs[t] for t in ids[first:]]
    text = "".join(pieces)
    question = conversation["messages"][0]["content"]
    groups = [calc_result_spans(text, level) if level >= 1 else [], [], [], []]
    if metamath:
        if level >= 2:
            groups[1] = [m.span() for m in _ANNOTATION.finditer(text)]
        if level >= 3:
            groups[2] = new_number_spans(text, question, groups[0] + groups[1])
        opening = opening_span(text, question) if open_mask else None
        groups[3] = [opening] if opening else []
    if not any(groups):
        return mask, counts
    new_mask = list(mask)
    ends = list(accumulate(map(len, pieces)))
    for g, spans in enumerate(groups):
        counts[g] = len(spans)
        for start, end in spans:
            k = bisect_right(ends, start)  # the first token that ends after the span's start
            while k < len(ends) and ends[k] - len(pieces[k]) < end:
                if new_mask[first + k] == 1:
                    new_mask[first + k] = 0
                    counts[-1] += 1
                k += 1
    return new_mask, counts


def show_masked(ids, old_mask, new_mask, tok_strs, limit=600):
    """The supervised text of a conversation with the newly masked tokens in [brackets], for the log."""
    out, inside = [], False
    for t, a, b in zip(ids, old_mask, new_mask):
        if a != 1:
            continue
        if (b == 0) != inside:
            inside = not inside
            out.append("[" if inside else "]")
        out.append(tok_strs[t])
    if inside:
        out.append("]")
    return "".join(out)[:limit].replace("\n", " / ")
