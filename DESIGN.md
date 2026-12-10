# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed | saved | they define the run; a resume checks that the command line matches them |
| alpha, half-life, epsilon | saved | a resume must use the same settings; they may be left out on resume |
| table Q (11 × 11) | saved | what was learned; `null` in the file for the `-inf` cells of orders that do not fit |
| visit counts per (state, action) | saved | the step size of the next update is `alpha / (1 + visits / half_life)`; without them the step size would restart at alpha |
| agent's random generator (PCG64 state) | saved | epsilon-greedy draws from it; a fresh generator would explore differently from the single run |
| shop: stock, day in the 100-day episode, demand generator state | saved (`InventoryEnv.get_state`) | the next demand and the point where the episode is cut off depend on them |
| current state (stock) | saved | the next action is chosen in it; checked against the shop's stock on load |
| days trained so far | saved | `evaluate` reports the total over all sessions |
| format name, version, SHA-256 of the data | saved | to refuse other files, other versions and edited or damaged files |
| legality mask, transition model P and R | recomputed | they follow from the fee alone (`legal_mask`, `transition_model`) |
| greedy policy, score | recomputed in `evaluate` | they follow from Q; saving them could only make them disagree with Q |
| optimum (value iteration) | recomputed in `evaluate` | it takes milliseconds and depends only on the fee |

The program is deterministic, so a checkpoint could hold only the fee, the seed and the number of days, and `--resume` could replay all earlier days. I do not do that because:

- **Cost grows with history.** In a test run `train --days 100000` took about 2 s, so every resume would cost about 2 s per 100 000 days already trained, again and again, while my checkpoint stays about 2.8 KB and loads at once whatever the number of days.
- **Replay is fragile.** It only gives the same table if *everything* is unchanged: the code of my three functions, the numpy random stream, `lab08_core.py`. A change to any of them would silently turn the old run into a different one. A checkpoint stores the result itself, so it stays valid; the hash and the version field make a damaged or foreign file fail loudly.
- **It is not remembering.** The lab requires that resuming does not replay the earlier days; `test_resume_does_not_replay` checks that resuming for 10 days steps the shop exactly 10 times.

## 2. Tools and storage

- **Checkpoint format: JSON** (standard library `json`). Alternative: `numpy.savez` / pickle. JSON is readable in a text editor, safe to load (pickle can run code), and Python writes floats with `repr`, which reads back to the same bits, so the bit-for-bit requirement holds (tested). The numpy generator states are already plain dicts of integers. The cost is a few KB of text, which does not matter for an 11 × 11 table.
- **Command line library: `argparse`** (standard library). Alternative: `click` / `typer`. argparse needs no extra dependency, supports sub-commands, and its `type=` functions let me reject out-of-range values (e.g. `--alpha 0`) with a one-line message and exit code 2.
- **Test tool: `pytest`.** Alternative: `unittest`. pytest gives `tmp_path` for checkpoint files, `capsys` for stdout/stderr, `monkeypatch` to count environment steps, and `parametrize` to run one test over many resume splits and many kinds of damage.
- **Dependency pinning: `requirements.txt` with `==`** (`numpy==2.2.6`, `pytest==8.3.5`). Alternative: `uv` with `uv.lock`. pip and venv come with Python, so a stranger needs nothing else; with only two direct dependencies a lock file adds little. numpy 2.2.6 has wheels for Python 3.12. The package runs from the repository root, so `-e .` is not needed.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`). Alternative: GitLab CI / none. It is built into GitHub, runs on every push and pull request with Python 3.12, installs from `requirements.txt` exactly as the README says, runs `pytest`, then a train, resume, evaluate smoke test.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file missing | `error: checkpoint not found: …`, exit 1 | `test_missing_checkpoint`, `test_real_process_has_no_traceback` |
| truncated / empty / not JSON | `error: checkpoint is damaged (not valid JSON)`, exit 1 | `test_damaged_checkpoint` (truncate, empty, not JSON) |
| valid JSON but a value edited | hash mismatch, `error: checkpoint is damaged …`, exit 1 | `test_damaged_checkpoint` (edit value) |
| unknown format version | `error: checkpoint format version 99 is not supported`, exit 1 | `test_damaged_checkpoint` (version) |
| argument missing or out of range | argparse usage + one-line error, exit 2 | `test_bad_arguments` (10 cases), `test_compare_needs_two_seeds` |
| resume with other fee / seed | `error: --seed 5 does not match the checkpoint (seed = 4)`, exit 1 | `test_resume_fee_or_seed_mismatch` |
| resume with other alpha / half-life / epsilon | same kind of message, exit 1 | `test_resume_setting_mismatch` |
| any of the above with `--out` given | `--out` is not created, and an existing `--out` is left unchanged | `assert_clean_failure` in the tests above, `test_failed_resume_keeps_old_out` |
| crash while writing | the checkpoint is written to a temporary file and renamed, so `--out` is never half-written | by construction (`checkpoint.save`) |

**Not handled:** two `train` commands resuming from the same file at the same time. Both would read the same state and the last one to finish would overwrite the other's work without warning. Handling it would take a lock file next to the checkpoint (created exclusively at start, removed at the end), or a "generation" counter in the file and a refusal to write when the file on disk has changed since it was read.


## 4. AI-use declaration

I used one AI tool for this lab: **Aside**, an AI browser agent based on Anthropic's Claude. I did not use other models or assistants.

I used Aside as an assistant during development. I directed the work, made decisions about the implementation, reviewed the generated code and documentation, and checked the results. I remained responsible for the project and made sure I understood how the implementation works.

- **How I used AI:** Aside helped me write and organize the program, tests and documentation. It generated the code in `shoplearn/training.py`, `shoplearn/checkpoint.py`, `shoplearn/cli.py`, `shoplearn/__main__.py`, the tests in `tests/`, the CI workflow `.github/workflows/tests.yml`, `requirements.txt`, additions to `.gitignore`, `README.md` and this `DESIGN.md`. It also copied my three Lab 07 functions from my Lab 07 notebook into `shoplearn/learners.py` and added docstrings.
- **Testing assistance:** Aside ran the program and tests during development. The timing in section 1 and the first numbers in `README.md` come from those program runs.
- **My own work:** The three functions in `shoplearn/learners.py` are my original Lab 07 functions, unchanged except for docstrings. `lab08_core.py` is the supplied file and remains unchanged.
- **What I did:** I guided and supervised the AI agent throughout development, reviewed its output, checked the implementation and evaluated the results. I created the repository from the template, uploaded the files, checked the GitHub Actions results and independently ran the tests and commands in Google Colab. I also reviewed the code and the checkpoint and resume logic to understand how the program works and to be able to explain my implementation.
- **Verification results:** The output is saved in `logs/colab_run_2026-12-10.txt` (42 tests passed; training for 1000 + 2000 days produced the same `q_sha256` as training for 3000 days at once; a missing checkpoint file produced a one-line error).

