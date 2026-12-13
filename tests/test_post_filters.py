"""
Tests of the selection filters (post_filters.py) and of the data configs that use them (CPU, no data, < 1 s):

    python -m unittest tests.test_post_filters

The records below are hand-written test cases in the catalog's conversation format; they are never training data.
"""

import os
import glob
import json
import unittest

import post_filters
from nanochat.datapipe import load_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORMAT_LINE = "Solve the following problem with a Python program."  # stands in for TinyGSM's fixed first line


def conversation(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def tinygsm(question, code):
    return conversation(f"{FORMAT_LINE}\n{question}", f"```python\n{code}\n```")


class TinyGSMChange(unittest.TestCase):
    keep = staticmethod(post_filters.tinygsm_change)

    def test_change_asked(self):
        record = tinygsm("Tom had 20 apples. He bought some more and now has 35 apples. How many apples did he buy?",
                         "def simple_math_problem() -> int:\n    bought = 35 - 20\n    result = bought\n    return result")
        self.assertTrue(self.keep(None, record))

    def test_result_asked(self):
        record = tinygsm("Tom had 20 apples. He bought 15 more. How many apples does he have now?",
                         "def simple_math_problem() -> int:\n    result = 20 + 15\n    return result")
        self.assertFalse(self.keep(None, record))

    def test_sharing_and_long_solutions_left_out(self):
        record = tinygsm("Tom had 20 apples and gave half of them away. Now he has 10. How many did he give away?",
                         "def simple_math_problem() -> int:\n    result = 20 - 10\n    return result")
        self.assertFalse(self.keep(None, record))  # "half": sharing
        record = tinygsm("Tom had 20 apples. He bought some more and now has 35 apples. How many apples did he buy?",
                         "def simple_math_problem() -> int:\n    a = 35 - 20\n    b = a * 2\n    c = b // 2\n    return c")
        self.assertFalse(self.keep(None, record))  # not only plus and minus

    def test_not_a_tinygsm_record(self):
        self.assertFalse(self.keep(None, conversation("How many did he buy?", "He bought 15.")))
        self.assertFalse(self.keep(None, {"messages": []}))


class PythonFunction(unittest.TestCase):
    keep = staticmethod(post_filters.python_function)

    def test_short_function_kept(self):
        record = conversation("Write a Python function that returns the square of a number.",
                              "Here is the function:\n```python\ndef square(x):\n    return x * x\n```\nIt multiplies x by itself.")
        self.assertTrue(self.keep(None, record))

    def test_left_out(self):
        code = "```python\ndef square(x):\n    return x * x\n```"
        self.assertFalse(self.keep(None, conversation("Write a function that returns the square of a number.", code)))
        self.assertFalse(self.keep(None, conversation("Write a Python class.", "```python\nclass A:\n    def f(self):\n        return 1\n```")))
        self.assertFalse(self.keep(None, conversation("Write a Python function.", "```python\ndef f():\n    return input()\n```")))
        self.assertFalse(self.keep(None, conversation("Write a Python function.", "```js\nfunction f() { return 1; }\n```")))
        long_code = "```python\ndef f():\n" + "".join(f"    x{i} = {i}\n" for i in range(30)) + "    return 0\n```"
        self.assertFalse(self.keep(None, conversation("Write a Python function.", long_code)))  # over 25 lines
        three_turns = {"messages": conversation("Write a Python function.", code)["messages"] * 2}
        self.assertFalse(self.keep(None, three_turns))


class DataConfigs(unittest.TestCase):

    def test_every_filter_resolves(self):
        """Every filter named by a data config is a function of the repository (the pipeline imports it by name)."""
        found = 0
        for path in sorted(glob.glob(os.path.join(ROOT, "configs", "data", "*.json"))):
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
            for kind in ("pretrain", "sft"):
                for name, spec in config.get(kind, {}).items():
                    if "filter" in spec:
                        self.assertTrue(callable(load_filter(spec["filter"])), f"{path}: {name}")
                        found += 1
        self.assertGreater(found, 10)

    def test_final_config_is_the_trained_one(self):
        """The names and specs of the submitted model's sources: changing any of them changes its data fingerprints."""
        with open(os.path.join(ROOT, "configs", "data", "final.json"), encoding="utf-8") as f:
            config = json.load(f)
        self.assertEqual({k: v for k, v in config.items() if k != "comment"}, {
            "pretrain": {
                "fineweb": {"registry": "fineweb", "num_shards": 4},
                "finemath": {"registry": "finemath", "num_shards": 5},
                "codeparrot": {"registry": "codeparrot", "num_shards": 4},
            },
            "sft": {
                "gsm8k": {"registry": "gsm8k"},
                "mbpp": {"registry": "mbpp"},
                "tinygsm_all": {"registry": "tinygsm"},
                "metamathqa": {"registry": "metamathqa"},
                "tinygsm_change": {"registry": "tinygsm", "filter": "post_filters:tinygsm_change"},
                "pyfunc": {"registry": "smoltalk", "filter": "post_filters:python_function"},
            },
        })

    def test_one_spec_per_source_name(self):
        """A source name means one spec in every config that names it (a different spec would rebuild it in place)."""
        specs = {}
        for path in sorted(glob.glob(os.path.join(ROOT, "configs", "data", "*.json"))):
            if os.path.basename(path) in ("baseline.json", "example_math_code.json", "smoke.json"):
                continue  # the starter kit's own configs (tinygsm and smoltalk have other sizes there)
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
            for kind in ("pretrain", "sft"):
                for name, spec in config.get(kind, {}).items():
                    self.assertEqual(specs.setdefault((kind, name), spec), spec, f"{path}: {name}")


if __name__ == "__main__":
    unittest.main()
