"""
Dry run of the experiment runner (runs/experiment.sh) with stub `uv`, `python` and `torchrun` that only record their
arguments (no GPU, no data, < 1 s):

    python -m unittest tests.test_runner

Checks the order of the stages, and that every training command parses to exactly the options of the command that
trained the submitted model (the same options and values; the run and checkpoint names differ), for 4 GPUs and 1 GPU.
"""

import os
import shlex
import shutil
import tempfile
import unittest
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "runs", "experiment.sh")

# The commands that produced the submitted model (checkpoint names in the comments), with the runner's names in their
# place: d14 (pretraining), sft_g2p4 (fine-tuning), sft_g2p4_avg (the average), rl_final (RL). --run is W&B only.
RECIPE = [
    ("prepare_data", "--config configs/data/final.json"),
    ("prepare_data", "--rl"),
    ("tok_train", ""),
    # pretraining: d14-mathcode
    ("base_train", "--depth=14 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json "
                   "--num-iterations=3750 --batch-size=512 --device-batch-size=32 --model-tag=d14 --run=dummy"),
    # fine-tuning: one run of the G2+P4 variant (code8-gp4-r3), its options in the order they were given
    ("chat_sft", "--run=dummy --model-tag=d14 --output-tag=sft_g2p4 "
                 "--mixture=gsm8k:2,mbpp:8,tinygsm_all:2,metamathqa:2,tinygsm_change:32,pyfunc:4 --device-batch-size=32 "
                 "--val-every=0 --save-every=-1 --batch-size=256 --calc-mask=2 --open-mask=1 --save-every=437"),
    # the average of fine-tuning step 1311 and the final step
    ("soup", "sft_g2p4_avg sft_g2p4:1311 sft_g2p4 --source sft --base d14"),
    # RL 6e7 from the average (tok1-tok1-c3-r1-6e7)
    ("chat_rl", "--model-tag sft_g2p4_avg --output-tag rl_final --math-tokens 6e7 --code-tokens 0 --run dummy --save-every 100"),
    ("make_submission", "--model rl:rl_final --runner runs/experiment.sh --data-card configs/data_card.json --out submission"),
    ("evaluate", "--submission submission --output results/rl_final.json"),
]
DISTRIBUTED = {"base_train", "chat_sft", "chat_rl", "evaluate"}  # launched with torchrun when NPROC > 1

STUB = """#!/bin/bash
printf '%s' "$(basename "$0")" >> "$STUB_LOG"
for a in "$@"; do printf ' %q' "$a" >> "$STUB_LOG"; done
echo >> "$STUB_LOG"
"""


def options(args):
    """Positional arguments and {--option: value} of an argparse command line; the last occurrence of an option wins."""
    positional, opts, i = [], {}, 0
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            if "=" in a:
                key, value = a.split("=", 1)
            elif i + 1 < len(args) and not args[i + 1].startswith("--"):
                key, value, i = a, args[i + 1], i + 1
            else:
                key, value = a, True
            opts[key] = value
        else:
            positional.append(a)
        i += 1
    return positional, opts


def run_runner(nproc, cwd):
    """Runs a copy of the runner with recording stubs; returns (exit code, output, [[program, args...], ...])."""
    tmp = tempfile.mkdtemp(prefix="runner_dry_")
    try:
        repo, stubs = os.path.join(tmp, "repo"), os.path.join(tmp, "stubs")
        os.makedirs(os.path.join(repo, "runs"))
        os.makedirs(os.path.join(repo, ".venv", "bin"))
        os.makedirs(stubs)
        shutil.copy2(RUNNER, os.path.join(repo, "runs", "experiment.sh"))
        for name in ("uv", "python", "torchrun", "curl"):
            path = os.path.join(stubs, name)
            with open(path, "w") as f:
                f.write(STUB)
            os.chmod(path, 0o755)
        with open(os.path.join(repo, ".venv", "bin", "activate"), "w") as f:
            f.write(f'export PATH="{stubs}:$PATH"\n')
        log = os.path.join(tmp, "commands.log")
        open(log, "w").close()
        env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": tmp, "STUB_LOG": log, "NPROC": str(nproc),
               "NANOCHAT_BASE_DIR": os.path.join(tmp, "base")}
        result = subprocess.run(["bash", os.path.join(repo, "runs", "experiment.sh")], cwd=cwd or tmp, env=env,
                                capture_output=True, text=True)
        with open(log) as f:
            commands = [shlex.split(line) for line in f if line.strip()]
        return result.returncode, result.stdout + result.stderr, commands
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class RunnerDryRun(unittest.TestCase):

    def check(self, nproc):
        code, output, commands = run_runner(nproc, cwd=None)
        self.assertEqual(code, 0, output)
        self.assertEqual(commands[0], ["uv", "sync", "--extra", "gpu"])
        commands = commands[1:]
        self.assertEqual(len(commands), len(RECIPE), commands)
        for command, (script, expected) in zip(commands, RECIPE):
            if script in DISTRIBUTED and nproc > 1:
                launcher = ["torchrun", "--standalone", f"--nproc_per_node={nproc}", "-m", f"scripts.{script}", "--"]
            else:
                launcher = ["python", "-m", f"scripts.{script}"]
            self.assertEqual(command[:len(launcher)], launcher, command)
            self.assertEqual(options(command[len(launcher):]), options(shlex.split(expected)), command)

    def test_four_gpus(self):
        self.check(4)

    def test_one_gpu(self):
        self.check(1)

    def test_gpu_count_that_rl_cannot_use(self):
        code, output, commands = run_runner(3, cwd=None)
        self.assertNotEqual(code, 0)
        self.assertIn("divides 16", output)
        self.assertEqual(commands, [])  # stops before anything runs

    def test_repository_files_only(self):
        """Every file the runner names is in the repository."""
        for path in ("configs/data/final.json", "configs/mixtures/example_math_code.json", "configs/data_card.json",
                     "post_filters.py", "scripts/soup.py", "runs/experiment.sh", "uv.lock"):
            self.assertTrue(os.path.isfile(os.path.join(ROOT, path)), path)


if __name__ == "__main__":
    unittest.main()
