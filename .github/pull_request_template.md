<!-- What does this change, and why? One or two sentences. Link the experiment note if there is one. -->

- [ ] No fixed file changed (CI checks it; locally: `bash tools/check_fixed_files.sh`)
- [ ] If code in `nanochat/`, `scripts/` or `runs/` changed: `bash runs/smoke_cpu.sh` still passes
- [ ] Training data comes from the catalog through `scripts/prepare_data.py`, with nothing generated or written by a model
- [ ] No checkpoints, data or tokens in the diff
- [ ] Results that drive a decision are recorded in `experiments/`
