# ag_harness

**An agent loop that searches architectures for your model until it reaches a target score.** You bring a working model, its data, a scoring function and a target number. Claude agents propose new architectures and training settings. The harness trains and scores each one in a sandbox, and the scores decide what to try next. At the end, the best model is retrained and scored once on your test split.

We validated it by reproducing published models from their base architectures, with the agents given only the paper's number ([results](#validation)), and by surpassing a published plant enhancer model with an architecture search and fine-tuning of a pretrained Borzoi ([results](#architecture-search--fine-tuning-from-a-pretrained-model)).

## How it works

![Agent loop](docs/agent_loop.png)

1. **Input:** your base model, a task description, the data loader and scorer, and the target: a published number to reach (`mode: reproduce`) or to beat by a margin such as 1.05 × (`mode: improve`, `target_factor`). The agents see the number but not its source.
2. **Search-space agent:** decides which modules stay fixed, which get swapped and which settings get tuned. It can search the web. When it revises the space, it must give the evidence for each choice, and it cannot drop a choice that no candidate has tried yet.
3. **Bandit:** picks whose turn it is. Each turn trains one new model.
   - **Exploiter:** tunes a top model's settings (learning rate, weight decay, width).
   - **Explorer:** swaps in a module, e.g. concatenation → FiLM, or CNN → dilated CNN.
   - Before writing a candidate, each predicts its gain; the next call shows its past predictions next to the actual results.
4. **Sandbox:** trains the candidate and scores it on val. Agent code never runs outside the sandbox.
5. **Ledger:** records every candidate and score. The loop calls the search-space agent again when progress stalls or the space is mostly tried. While the best score is below the target, the run does not stop early.
6. **Finalize:** retrains the best val model, scores test once, and writes `final.json` and `best/`. When the final training is longer than the search budget, it can retrain the top 3 at that length and keep the one best on val (`reselect_top3: final`); the agents are told both lengths up front.

The loop itself is plain Python (`harness/driver.py`). Agents write only search spaces and model code, and each call is a fresh `claude -p` session that sees only its own run. Before each call, the loop writes the agent a summary of the run so far; `.claude/agent-memory/` specifies what goes into it.

## Quick start

    harness/bin/setup.sh                       # once per server: .venv, packages, then `agh doctor`
    harness/bin/agh new-case my_model          # copies cases/_template → cases/my_model/
    # edit cases/my_model/: data_loader.py, base/model.py, base/train_config.py, task.md, budget.yaml
    harness/bin/agh check-case my_model        # size check + short training + time estimate (no agents)
    harness/bin/agh init-run my_model r1
    nohup harness/bin/agh loop my_model r1 > runs/my_model/r1/loop.log 2>&1 &

When the loop finishes, `runs/my_model/r1/final.json` has the test score and the ratio to target. `best/` has the winning code and the command to rerun it. To see what changed, run `diff runs/my_model/r1/cands/000/model.py runs/my_model/r1/best/model.py`.

- **Try it first:** the template runs as is, using a toy sequence model with a context input. Run the commands once unchanged, then replace the toy parts with your own.
- **No free GPU:** prefix any command with `AGH_DEVICE=cpu`.
- **Steer a running search:** write instructions into `runs/<case>/<run>/steer.md`, e.g. "stop trying attention". Every later agent call sees them.
- **Constraints:** list them under `notes_for_agents` in `budget.yaml`, e.g. "keep the encoder".
- **Requirements:**
  - Linux, with an NVIDIA GPU or `AGH_DEVICE=cpu`
  - `bwrap` (bubblewrap)
  - Python 3.10 or newer
  - Claude Code installed and logged in

For the file contract, all `budget.yaml` keys, the commands and the run-folder layout, see [docs/USAGE.md](docs/USAGE.md).

## Cost

Each candidate takes one agent call (1–5 min, about $0.3 with Opus) plus one training run. A 30-candidate run costs about $10 in agent calls, plus 30 × your training time. `check-case` prints an estimate.

## Validation

Each search started from the paper's base model and was given only the paper's number, never the paper itself. Both columns are test scores; the reproduced scores come from the model the search picked, trained once.

| Paper | Task | Paper's performance | Reproduced (mean ± std, n runs) |
|---|---|---|---|
| XChrom | Peak accessibility for unseen cells from their RNA | auROC 0.83 | 0.826 ± 0.002 (n = 3) |
| ZEN | Zero-shot neural decoding of unseen mice | 0.437 | 0.426 (n = 1) |
| scooby | Single-cell RNA coverage from a cell embedding | Pearson 0.501 | 0.474 (n = 1) |

What the search changed in the base architecture (orange = new module):

![Before/after architectures](docs/arch_changes.png)

The validation data are lab-internal and not part of this repository.

### Architecture search + fine-tuning from a pretrained model

Jores et al. (2026, [bioRxiv 10.64898/2026.04.26.720828](https://doi.org/10.64898/2026.04.26.720828)) measured enhancer activity of plant DNA with STARR-seq and trained **plantGREP**, a CNN that predicts it from 170-bp sequences. We took one part of their task: activity in tobacco leaves under four conditions (light, dark, warm, cold) and in maize leaf protoplasts, scored as the mean test R² over these 5 targets on the paper's split. plantGREP reaches 0.6275 there (computed from the authors' published single-model predictions).

Instead of the paper's model, the search started from Borzoi (pretrained on human and mouse genome tracks) with a new linear head, and had to reach 1.05 × plantGREP (`mode: improve`, `target_factor: 1.05`). The agents changed both the architecture and the fine-tuning recipe. Candidates were trained for 4 epochs; the top 3 were retrained for 10 epochs and picked on validation (`reselect_top3: final`).

| Model | Test mean R² (5 targets) |
|---|---|
| plantGREP (paper) | 0.6275 |
| Borzoi + linear head, before the search | 0.514 (validation, 4 epochs) |
| After the search, 3 runs | 0.643 ± 0.025 (0.661, 0.615, 0.653) |
| Best run | **0.661 = 1.053 × plantGREP** |

Only one of the three runs reached 1.05 ×. The weakest run picked a constant learning rate that lost accuracy when trained longer for the final model; since then `init-run` tells the agents the final training length.

What the search changed in Borzoi (orange = new module):

![Borzoi before/after for plant enhancers](docs/arch_changes_plant.png)

## Limitations

- **Results can differ from run to run.** In the validation cases, the search found architectures that reach the target score. But the agents are LLMs, so each run can take a different path and end with a different architecture and score. Do not rely on a single run; run it several times (`harness/bin/chain.sh`).
- **The explorer can be under-used.** In the scooby run, the explorer's first candidate scored poorly, and the bandit then gave every remaining turn to the exploiter. That run only tuned the base model's settings and never tried a new module. Each agent now gets at least 2 of every 8 turns, but check the agent column in `LEDGER.md` to make sure modules were actually tried.
- **Reward hacking is a risk.** Agents optimise the score they are given, so a gap in the evaluation can raise the score without a better model. In the ZEN case, candidates normalised over the test trials evaluated together in one batch and scored 1.21 × the paper; we closed the gap by evaluating one trial at a time and discarded those runs. Keep `EVAL_BATCH = 1`, and read the winning code in `best/` before trusting a number.

## Contributors

- [wns823](https://github.com/wns823) (SJYang)
- Claude (Anthropic), via Claude Code: co-authored the code and documentation
