"""Selection filters for post-training sources, used by the data pipeline as "filter": "post_filters:<name>".

Each filter only selects (True = keep) and never changes a conversation. The *_short ones mirror the published
definitions of the evaluation subsets (course README, section 1): gsm8k_easy = GSM8K problems that need at most 2
calculation steps, mbpp_easy = MBPP problems with a short reference solution (at most 3 lines).

The record is the catalog's conversation, {"messages": [user, assistant]}:
  GSM8K       the assistant content is a list of parts, one "python" part per calculator call (<<...>> in GSM8K)
  MBPP        the assistant content is the reference code in a ```python block
  MetaMathQA  the assistant content is plain text ending in "The answer is: ..."

The module sits at the repository root because the data pipeline imports a filter by its module name, and the spec
string "post_filters:<name>" is part of every built source's fingerprint. Build from the repository root, e.g.
    python -m scripts.prepare_data --config configs/data/final.json
The data configs that use these filters are in configs/data/ (final.json for the submitted model, the others for the
fine-tuning studies). Only tinygsm_change and python_function are in the final recipe.
"""

import ast
import re


def _messages(record):
    messages = record.get("messages") if isinstance(record, dict) else None
    return messages if isinstance(messages, list) and len(messages) >= 2 else None


def gsm8k_short(document, record):
    """GSM8K problems whose reference solution makes at most 2 calculator calls."""
    messages = _messages(record)
    parts = messages[-1].get("content") if messages else None
    if not isinstance(parts, list):
        return False
    return sum(isinstance(p, dict) and p.get("type") == "python" for p in parts) <= 2


def mbpp_short(document, record):
    """MBPP problems whose reference solution has at most 3 non-empty lines."""
    messages = _messages(record)
    code = messages[-1].get("content") if messages else None
    if not isinstance(code, str):
        return False
    lines = code.strip().split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return sum(1 for line in lines if line.strip()) <= 3


def _question_answer(record):
    messages = _messages(record)
    if not messages:
        return None, None
    question, answer = messages[0].get("content"), messages[-1].get("content")
    if not isinstance(question, str) or not isinstance(answer, str):
        return None, None
    return question, answer


def metamathqa_short(document, record):
    """MetaMathQA problems solved forward with at most 2 equations ('=' signs), leaving out the rewritten 'unknown
    variable x' problems (MetaMathQA's backward-reasoning kinds)."""
    question, answer = _question_answer(record)
    if question is None:
        return False
    return "unknown variable" not in question.lower() and answer.count("=") <= 2


def metamathqa_forward(document, record):
    """MetaMathQA without its backward-reasoning kinds (about a third of it), whose questions end in '... what is the
    value of unknown variable x?' and whose answers start 'To solve this problem, we need to determine the value of
    x'. That template shows up in the models' failed answers to plain arithmetic questions ('What is 90 times 37?')."""
    question, _ = _question_answer(record)
    if question is None:
        return False
    return "unknown variable" not in question.lower()


_NUMBER = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_FINAL = re.compile(r"(?:####|answer is:?)\s*\$?\s*(" + _NUMBER + ")")


def _value(text):
    return float(text.replace(",", ""))


def gsm8k_one(document, record):
    """GSM8K problems solved with exactly one calculation, done with the calculator, whose result is the final answer:
    compute once, then stop, as in the arithmetic subset. Some GSM8K calculations have no call ("3*50 = 150"), so one
    call is not enough: the answer must have no "=" other than the one in front of the call."""
    messages = _messages(record)
    parts = messages[-1].get("content") if messages else None
    if not isinstance(parts, list):
        return False
    results = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "python_output"]
    before = [a.get("text", "") for a, b in zip(parts, parts[1:]) if isinstance(b, dict) and b.get("type") == "python"]
    equals = sum(p.get("text", "").count("=") for p in parts if isinstance(p, dict))
    if equals > 1 or (equals == 1 and not (before and re.search(r"=\s*\$?\s*$", before[0]))):
        return False  # a calculation without a call
    final = _FINAL.search(parts[-1].get("text", "")) if parts and isinstance(parts[-1], dict) else None
    if len(results) != 1 or not final or not re.fullmatch(_NUMBER, results[0].strip()):
        return False
    return _value(results[0].strip()) == _value(final.group(1))


def metamathqa_one(document, record):
    """MetaMathQA problems solved forward with exactly one equation, whose result is the final answer. GSM8K's raw
    annotations in the text (<<3*4=12>>) do not count as equations."""
    question, answer = _question_answer(record)
    if question is None or "unknown variable" in question.lower():
        return False
    text = re.sub(r"<<[^<>]*>>?", "", answer)
    result = re.search(r"=\s*\$?\s*(" + _NUMBER + ")", text)
    final = _FINAL.findall(text)
    return text.count("=") == 1 and bool(result) and bool(final) and _value(result.group(1)) == _value(final[-1])


_TIMES_X = re.compile(r"(?<=[\d)%])\s*[xX]\s*(?=[$\d(])")
_VARIABLE = re.compile(r"(?<![A-Za-z'’])[b-hj-zB-HJ-Z](?![A-Za-z'’])")
_ALGEBRA_OPENING = re.compile(r"\s*(?:let(?:'s|’s| us)?\s+(?:assume|call|represent|denote|say|suppose|define|set|use|the\b|"
                              r"[a-z]\b)|assume\b|suppose\b|we can (?:set up|write|represent)|to solve this problem, we "
                              r"need to determine the value)", re.IGNORECASE)


def metamathqa_plain(document, record):
    """MetaMathQA problems worked out with plain arithmetic: no backward problem ("unknown variable x"), no unknown
    named in the answer (an algebra opening or a single-letter variable), and no raw <<...>> calculator annotations.
    In calc1, 63% of the arithmetic answers opened like the backward problems ("Let's represent the number as x")."""
    question, answer = _question_answer(record)
    if question is None or "unknown variable" in question.lower() or "<<" in answer:
        return False
    return not _ALGEBRA_OPENING.match(answer) and not _VARIABLE.search(_TIMES_X.sub(" * ", answer))


# SmolTalk's few questions about bare numbers ("Calculate 19 x 21."), the only ones in the post-training catalog
_OPERATIONS = set("""plus minus times divided multiplied multiply divide add added adding subtract subtracted subtracting multiplying
dividing sum product difference quotient percent percentage""".split())
_ARITH_WORDS = _OPERATIONS | set("""what is are what's whats the result results value values answer answers total of to and by from between when
calculate compute evaluate solve simplify find determine work out how much many does do equal equals following expression problem
equation operation operations math mathematical simple basic question can could would you tell me give a an for it if i we us this
that these with number numbers two three four using use hi hello hey in into get you your please my quick quickly calculation sums
let let's know need help exact correct order then also only just be will which has have or s""".split())
_LATEX = (("\\times", " times "), ("\\cdot", " times "), ("\\div", " divided by "), ("\\%", "%"), ("\\(", " "), ("\\)", " "),
          ("$", " "))
_EVAL_FORMAT = re.compile(r"\s*what is (?:-?\d+ (?:plus|minus|times) -?\d+|\(?-?\d+ [-+*] \(?-?\d+\)? [-+*] -?\d+\)?)\s*\??\s*", re.IGNORECASE)
_EQUATION = re.compile(r"\d\s*[)%]*\s*(?:[-+*/×÷x−]|times|plus|minus|divided by|multiplied by)\s*[($]*\s*\d[\d,.]*\s*[)%]*\s*=\s*"
                       r"\$?\s*-?\.?\d", re.IGNORECASE)


def arith_question(question):
    """A short question made only of numbers and arithmetic words, with an operation between at least two numbers.
    Questions in the exact form of the evaluation's arithmetic subset ("What is 12 plus 34?") do not count, so that no
    problem of the hidden test can slip in."""
    if not isinstance(question, str) or len(question) > 120 or "^" in question or _EVAL_FORMAT.fullmatch(question):
        return False
    q = question.lower().replace("’", "'")
    for latex, text in _LATEX:
        q = q.replace(latex, text)
    q = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", " * ", q)
    words = re.findall(r"[a-z']+", q)
    operation = re.search(r"\d\s*[)%]*\s*[-+*/×÷−]\s*[($]*\d", q) or any(w in _OPERATIONS for w in words) or "%" in q
    return ("\\" not in q and len(re.findall(r"\d[\d,]*(?:\.\d+)?", q)) >= 2 and bool(operation)
            and all(w in _ARITH_WORDS for w in words))


def smoltalk_arith(document, record):
    """SmolTalk conversations that start with such a question and a plain answer with a worked-out equation
    ("19 x 21 = 399"). Later turns may follow, since SmolTalk has almost no such question on its own (2 of 116,654)."""
    messages = _messages(record)
    if not messages or messages[0].get("role") != "user" or len(messages) % 2:
        return False
    texts = [m.get("content") for m in messages]
    if not all(isinstance(t, str) for t in texts) or sum(map(len, texts)) > 4000 or any("```" in t for t in texts):
        return False
    if any(_EVAL_FORMAT.fullmatch(t) for t in texts[0::2]):  # in any turn, as in arith_question
        return False
    return arith_question(texts[0]) and len(texts[1]) <= 600 and "\\" not in texts[1] and bool(_EQUATION.search(texts[1]))


_NEGATIVE_FINAL = re.compile(r"(?:####|The answer is:?)\s*\$?\s*-\s*\$?\d[\d,]*(?:\.\d+)?\s*$")


def metamathqa_negative(document, record):
    """MetaMathQA answers whose final answer is a negative number ("The answer is: -7"). The arithmetic subset has 25
    negative answers in 200 (a smaller number minus a larger one), and the models get almost none of them right: they
    compute -34 with the calculator, then answer 34 ("we take the absolute value"). GSM8K never has a negative answer."""
    question, answer = _question_answer(record)
    return question is not None and bool(_NEGATIVE_FINAL.search(answer.strip()))


_NUMBER_WORDS = _ARITH_WORDS | set("""one five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty
thirty forty fifty sixty seventy eighty ninety hundred thousand half quarter fifth tenth sixth eighth twice double doubled triple tripled thrice
more less fewer than greater smaller larger largest smallest biggest highest lowest consecutive integer integers odd even positive
negative whole certain same another first second last next remaining average mean median original increased decreased
reduced increasing decreasing reducing raised its itself ones other others each both among set list sequence digits digit ratio fraction
fractions there their they them was were been being obtained result resulted resulting gives giving given final up down at as but not such with
out off long so about exactly twentieth hundredth thousandth quarters thirds halves""".split())


def metamathqa_numbers(document, record):
    """MetaMathQA's plain-arithmetic answers (metamathqa_plain) to questions about bare numbers, without a story: "What is
    fifteen more than a quarter of 48?". They are the closest thing in MetaMathQA to the arithmetic subset."""
    question, answer = _question_answer(record)
    if question is None or len(question) > 200 or not re.search(r"\d", question):
        return False
    words = re.findall(r"[a-z']+", question.lower().replace("’", "'"))
    return all(w in _NUMBER_WORDS for w in words) and metamathqa_plain(document, record)


_WORD_OPERATION = re.compile(r"\d\s+(?:plus|minus|times|divided by|multiplied by)\s+\$?\d", re.IGNORECASE)


def metamathqa_words(document, record):
    """MetaMathQA's plain-arithmetic answers in which an operation between two numbers is written as a word ("40 minus 2"),
    in the question or the answer: the wording of the arithmetic subset."""
    question, answer = _question_answer(record)
    if question is None:
        return False
    return bool(_WORD_OPERATION.search(question) or _WORD_OPERATION.search(answer)) and metamathqa_plain(document, record)


_WORD_CALL = re.compile(r"\d[\d,.]*%?(?:\s+[a-z]+)?\s+(?:plus|minus|times|divided by|multiplied by)\s+(?:\$?\d[\d,.]*|one|two|three|four|"
                        r"five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|a?\s?hundred)(?:\s+[a-z]+)?"
                        r"\s+(?:equals|is equal to|is|makes|=)\s*\$?\s*$", re.IGNORECASE)


def gsm8k_words(document, record):
    """GSM8K answers that call the calculator right after an operation written in words ("There are 26 desserts because
    14 plus 12 equals <<14+12=26>>26"). It is the wording of the arithmetic subset ("What is 14 plus 12?") together with
    a calculator call, and almost nothing else in the post-training catalog has it: a few dozen GSM8K answers, against 8
    "N minus N" in MetaMathQA's 233K."""
    messages = _messages(record)
    parts = messages[-1].get("content") if messages else None
    if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
        return False
    return any(a.get("type") == "text" and b.get("type") == "python" and bool(_WORD_CALL.search(a.get("text", "")[-100:]))
               for a, b in zip(parts, parts[1:]))


# TinyGSM problems by type, for the python_math subset. Over the 8 d14 runs, python_math loses most of its points on two
# kinds of one-step problem: the change is unknown ("Dora had 186. Hugo took some. Now she has 77. How many did he take?",
# 51% right) or the start is ("John had some. Beverly took 76. Now he has 79. How many at first?", 53%). Problems that ask
# for the result are 84-99% right. Both kinds are rare in TinyGSM, whose problems mostly ask for the result.
_LEFT = re.compile(r"\b(?:now|left|remain(?:s|ing|ed)?|still has|still have)\b", re.IGNORECASE)
_START_ASKED = re.compile(r"\bhow (?:many|much)\b[^?]*(?:\b(?:at first|initially|originally|in the beginning|at the beginning|at the start|"
                          r"to start with|to begin with|in the first place)\b|\b(?:start|started|begin|began) with\b|"
                          r"\b(?:have|had|has) before\b)", re.IGNORECASE)
_VERB = (r"(?:take|give|eat|lose|sell|use|borrow|remove|donate|spend|receive|get|buy|find|collect|pick|add|break|drop|return|throw|"
         r"steal|earn|win|catch|bake|make|read|write|plant|deliver|lend|keep)")
_VERB_PASSIVE = (r"(?:taken|given|eaten|lost|sold|used|borrowed|removed|donated|spent|received|bought|found|collected|picked|"
                 r"added|broken|dropped|returned|thrown|stolen|earned|won|caught|delivered)")
_CHANGE_ASKED = re.compile(rf"\bhow (?:many|much)\b[^?]*(?:\bdid\b[^?]*\b{_VERB}\b|\b(?:were|was|have been|has been)\b[^?]*\b{_VERB_PASSIVE}\b)",
                           re.IGNORECASE)
_SHARING = re.compile(r"\b(?:each|every|per|equally|evenly|percent|half|twice|third|quarter|times)\b|%", re.IGNORECASE)


def _tinygsm(record):
    """(question, operations of its solution) of a TinyGSM conversation, the operations as ast class names ("Add", "Sub",
    "FloorDiv", ...), or (None, [])."""
    question, answer = _question_answer(record)
    if question is None or "```python" not in answer:
        return None, []
    question = question.split("\n", 1)[-1].strip()  # without the fixed first line of the python_math format
    code = answer.split("```python", 1)[1].split("```", 1)[0]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None, []
    return question, [type(n.op).__name__ for n in ast.walk(tree) if isinstance(n, (ast.BinOp, ast.AugAssign))]


def _plus_minus_story(record, words):
    """The question of a short TinyGSM problem with two or three numbers, solved with one or two plus or minus steps and
    without sharing, rates or percentages, or None."""
    question, _ = _question_answer(record)
    if question is None or len(question.split()) > words + 18:
        return None
    question, ops = _tinygsm(record)
    if question is None or len(question.split()) > words or not 1 <= len(ops) <= 2 or not set(ops) <= {"Add", "Sub"}:
        return None
    if _SHARING.search(question) or len(re.findall(r"\d[\d,]*(?:\.\d+)?", question)) not in (2, 3):
        return None
    return question


def tinygsm_start(document, record):
    """TinyGSM problems with plus and minus that ask for the start: something had an unknown amount, then known changes,
    then a known rest ("Mary lost 3 marbles and now has 12 left. How many did she have originally?")."""
    question, _ = _question_answer(record)
    if question is None or not _START_ASKED.search(question) or not _LEFT.search(question):
        return False
    return _plus_minus_story(record, 60) is not None


def tinygsm_change(document, record):
    """TinyGSM problems with plus and minus that ask for the change: a known start, an unknown change, a known rest ("He
    bought some more and now has 212. How many did he buy?")."""
    question, _ = _question_answer(record)
    if question is None or not _CHANGE_ASKED.search(question) or not _LEFT.search(question):
        return False
    return _plus_minus_story(record, 60) is not None


_COMPARED = re.compile(r"\bthan\b", re.IGNORECASE)  # "5 fewer stars than Nick": a comparison, not a story with gains


def tinygsm_start_got(document, record):
    """TinyGSM problems that ask for the start when something was received: an unknown start, then known gains, then a known
    total ("Alisha gave Melissa 6 more. Now she has 32. How many did she have at first?"). The other filter, tinygsm_start,
    finds almost only the opposite case (things given away, so the solution adds: 46 of the 52 problems of the strict
    version), and in code1 that taught the models to add for every unknown start: python_math's received type fell from 80
    to 36-47% right. NOT USED: probe5 found only 85 problems in 696,830, of poor quality (many "if she gives him $15, they
    have the same amount" puzzles with wrong solutions)."""
    question, _ = _question_answer(record)
    if question is None or not _START_ASKED.search(question) or _COMPARED.search(question):
        return False
    question, ops = _tinygsm(record)
    return (question is not None and len(question.split()) <= 60 and 1 <= len(ops) <= 2 and set(ops) == {"Sub"}
            and not _SHARING.search(question) and len(re.findall(r"\d[\d,]*(?:\.\d+)?", question)) in (2, 3))


def tinygsm_easy(document, record):
    """TinyGSM problems of at most 40 words solved with exactly one operation, like most python_math problems, but without
    floor division: python_math expects 301 / 14 = 21.5, not 21."""
    question, _ = _question_answer(record)
    if question is None or len(question.split()) > 58:
        return False
    question, ops = _tinygsm(record)
    return question is not None and len(question.split()) <= 40 and len(ops) == 1 and ops[0] != "FloorDiv"


# Short Python functions, the shape of mbpp_easy ("Write a function to ...", one test shown, a reference solution of at
# most 3 lines). The models score 2-5% on it. The catalog's SmolTalk (smol-smoltalk) holds StarCoder2 Self-OSS-Instruct
# conversations ("Write a Python function that ..." answered with code and tests) and Magicoder has Python problems with
# solutions; MBPP itself has only 474 training problems. The SFT pipeline gives a filter {"messages": [...]} only (no
# SmolTalk "source" field), so these filters select by content.

_CODE_BLOCK = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)


def _first_code_block(text):
    """(language, code) of the first fenced code block of a text, or (None, None)."""
    match = _CODE_BLOCK.search(text)
    return (match.group(1).lower(), match.group(2)) if match else (None, None)


def _python_function(record, max_answer, max_lines, python_asked):
    messages = _messages(record)
    if not messages or len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        return False
    question, answer = messages[0].get("content"), messages[1].get("content")
    if not isinstance(question, str) or not isinstance(answer, str) or len(answer) > max_answer or len(question) > 1500:
        return False
    if python_asked and "python" not in question.lower():
        return False
    language, code = _first_code_block(answer)
    if language not in ("python", "py", "python3") or code is None:
        return False
    lines = [line for line in code.splitlines() if line.strip()]
    return (0 < len(lines) <= max_lines and any(line.startswith("def ") for line in lines)
            and not any(line.startswith("class ") for line in lines) and "input(" not in code)


def python_function(document, record):
    """One question and one answer, where the question asks for Python and the answer's first code block is a short
    Python function: a top-level def, no class, no input(), at most 25 non-blank lines, and at most 2,000 characters in
    the whole answer (about 500 tokens: the evaluation generates at most 512)."""
    return _python_function(record, 2000, 25, True)


def python_function_loose(document, record):
    """The same with looser limits (4,000 characters, 60 lines, Python not named in the question), only to see in the
    probe what the limits leave out."""
    return _python_function(record, 4000, 60, False)
