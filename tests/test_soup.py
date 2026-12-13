"""
Tests of scripts/soup.py on tiny CPU checkpoints (random weights, made-up ledgers; no data, no GPU, ~20 s):

    python -m unittest tests.test_soup

The average must equal the mean of the ingredients, keep their dtypes, load strictly into the model, carry the union
of the ingredients' ledgers with each run counted once, refuse checkpoints of different base models, and never
overwrite an existing checkpoint.
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import subprocess

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.compute import ledger_add_stage, new_ledger, train_flops_by_term

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = dict(sequence_len=64, vocab_size=128, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, window_pattern="L")
DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}


def random_state(seed):
    """The state dict of a tiny GPT with random weights; half of the float tensors in bfloat16, like mixed saves."""
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = GPT(GPTConfig(**CONFIG))
    model.to_empty(device="cpu")
    model.init_weights()
    state = {}
    for i, (k, v) in enumerate(model.state_dict().items()):
        v = v.detach().clone()
        if v.is_floating_point():
            v = v + 0.1 * torch.randn_like(v)
            if i % 2:
                v = v.to(torch.bfloat16)
        state[k] = v
    return state


class SoupTest(unittest.TestCase):

    def setUp(self):
        self.base_dir = tempfile.mkdtemp(prefix="soup_test_")

    def tearDown(self):
        shutil.rmtree(self.base_dir, ignore_errors=True)

    # --- helpers ---------------------------------------------------------------------------------------------------
    def save(self, source, tag, step, state, ledger):
        d = os.path.join(self.base_dir, DIRS[source], tag)
        os.makedirs(d, exist_ok=True)
        torch.save(state, os.path.join(d, f"model_{step:06d}.pt"))
        with open(os.path.join(d, f"meta_{step:06d}.json"), "w", encoding="utf-8") as f:
            json.dump({"step": step, "model_config": CONFIG, "compute_ledger": ledger}, f)

    def base(self, tag, seed):
        """A pretraining checkpoint: one base_train stage."""
        ledger = ledger_add_stage(new_ledger(), "base_train", 1.0e18, model_tag=tag, step=10)
        self.save("base", tag, 10, random_state(seed), ledger)
        return ledger

    def sft_run(self, tag, base_ledger, steps, seed):
        """An SFT run from a base checkpoint, saved at several steps: every save adds its own stage (a new uid), with
        the run's compute so far, as scripts/chat_sft.py does. Returns {step: (state, ledger)}."""
        saves = {}
        for i, step in enumerate(steps):
            ledger = ledger_add_stage(json.loads(json.dumps(base_ledger)), "sft", 1.0e16 * step, model_tag=tag, step=step)
            state = random_state(seed + i)
            self.save("sft", tag, step, state, ledger)
            saves[step] = (state, ledger)
        return saves

    def soup(self, *args):
        env = dict(os.environ, NANOCHAT_BASE_DIR=self.base_dir)
        return subprocess.run([sys.executable, "-m", "scripts.soup", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True)

    def load(self, source, tag):
        d = os.path.join(self.base_dir, DIRS[source], tag)
        steps = sorted(int(f[6:12]) for f in os.listdir(d) if f.startswith("model_"))
        self.assertEqual(len(steps), 1)
        state = torch.load(os.path.join(d, f"model_{steps[0]:06d}.pt"), map_location="cpu")
        with open(os.path.join(d, f"meta_{steps[0]:06d}.json"), encoding="utf-8") as f:
            return steps[0], state, json.load(f)

    # --- tests -----------------------------------------------------------------------------------------------------
    def test_two_steps_of_one_run(self):
        """The recipe's case: an early and the final checkpoint of one SFT run."""
        base_ledger = self.base("b", seed=0)
        saves = self.sft_run("r", base_ledger, [5, 9], seed=100)
        result = self.soup("avg", "r:5", "r", "--source", "sft", "--base", "b")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("uniform average of 2 checkpoints", result.stdout)
        self.assertIn("away from the soup", result.stdout)  # the --base spread line
        step, state, meta = self.load("sft", "avg")
        self.assertEqual(step, 9)  # saved under the latest ingredient step
        (a, _), (b, ledger9) = saves[5], saves[9]
        self.assertEqual(set(state), set(a))
        for k, v in state.items():
            self.assertEqual(v.dtype, a[k].dtype, k)  # dtypes kept
            if v.is_floating_point():
                expected = ((a[k].float() + b[k].float()) / 2).to(a[k].dtype)
                self.assertTrue(torch.equal(v, expected), k)  # the mean, computed in float32
            else:
                self.assertTrue(torch.equal(v, a[k]), k)
        # one run counted once, with its latest ingredient: base + the step-9 SFT stage (not step 5's as well)
        self.assertEqual([s["uid"] for s in meta["compute_ledger"]["stages"]], [s["uid"] for s in ledger9["stages"]])
        self.assertAlmostEqual(meta["compute_ledger"]["train_flops"], 1.0e18 + 9.0e16)
        self.assertEqual(train_flops_by_term([meta]), {"pretrain": 1.0e18, "sft": 9.0e16, "rl": 0.0})
        self.assertEqual(meta["soup"]["ingredients"], ["r:5", "r:9"])
        self.assertEqual(meta["model_config"], CONFIG)
        # loads strictly into the model, as nanochat.checkpoint_manager.build_model does
        with torch.device("meta"):
            model = GPT(GPTConfig(**meta["model_config"]))
        model.to_empty(device="cpu")
        model.load_state_dict(state, strict=True, assign=True)

    def test_two_runs_share_the_base_once(self):
        base_ledger = self.base("b", seed=0)
        s1 = self.sft_run("r1", base_ledger, [7], seed=10)
        s2 = self.sft_run("r2", base_ledger, [7], seed=20)
        result = self.soup("avg2", "r1", "r2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        _, _, meta = self.load("sft", "avg2")
        uids = [s["uid"] for s in meta["compute_ledger"]["stages"]]
        self.assertEqual(uids, [base_ledger["stages"][0]["uid"], s1[7][1]["stages"][1]["uid"], s2[7][1]["stages"][1]["uid"]])
        self.assertEqual(train_flops_by_term([meta]), {"pretrain": 1.0e18, "sft": 2 * 7.0e16, "rl": 0.0})

    def test_step_plus_and_copy(self):
        base_ledger = self.base("b", seed=0)
        saves = self.sft_run("r", base_ledger, [3, 6, 9], seed=30)
        result = self.soup("late", "r:6+")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        _, _, meta = self.load("sft", "late")
        self.assertEqual(meta["soup"]["ingredients"], ["r:6", "r:9"])
        result = self.soup("copy", "r:3")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("copy of r:3", result.stdout)
        step, state, meta = self.load("sft", "copy")
        self.assertEqual(step, 3)
        for k, v in saves[3][0].items():
            self.assertTrue(torch.equal(state[k], v), k)
        self.assertEqual(meta["compute_ledger"], saves[3][1])  # the same stages, uids included

    def test_refusals(self):
        base_b = self.base("b", seed=0)
        base_c = self.base("c", seed=1)
        self.sft_run("rb", base_b, [5], seed=40)
        self.sft_run("rc", base_c, [5], seed=50)
        result = self.soup("mixed", "rb", "rc")  # different pretraining runs
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("do not come from one pretraining run", result.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.base_dir, DIRS["sft"], "mixed")))
        self.assertEqual(self.soup("ok", "rb").returncode, 0)
        result = self.soup("ok", "rb")  # never overwrites
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to overwrite", result.stderr)
        result = self.soup("twice", "rb", "rb:5")  # the same checkpoint twice
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("listed twice", result.stderr)
        result = self.soup("nostep", "rb:4")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("has no step 4", result.stderr)
        leftovers = [d for d in os.listdir(os.path.join(self.base_dir, DIRS["sft"])) if ".tmp" in d]
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
