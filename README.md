# shoplearn: a Q-learner for the Lab 07 shop that remembers

Lab 08, LLMs, Agentic AI and Reinforcement Learning, Narxoz University.

`shoplearn` trains the tabular Q-learner of Lab 07 on the one-product shop in `lab08_core.py`,
saves everything it needs in a checkpoint, and continues from that checkpoint in a later session.
Training in several sessions gives **bit-for-bit the same table** as training once, and resuming
does not replay the earlier days. The discount factor is γ = 0.95 everywhere.

## Install (Python 3.12)

From a fresh clone:

```bash
git clone https://github.com/ayanaazat-sketch/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root with the virtual environment active.

## Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`).

## Train, resume, evaluate

Train 1000 days with a delivery fee of 200 and seed 0:

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.ckpt.json
```

Continue the same run for 2000 more days (`--out` may be the file you resume from):

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.ckpt.json --out shop.ckpt.json
```

Score the greedy policy of the saved table:

```bash
python -m shoplearn evaluate shop.ckpt.json
```

This prints one JSON object. With `numpy==2.2.6` the two sessions above printed

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649932, "optimum": 6065.478214693591, "regret": 633.3949360436591, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

and `train --fee 200 --days 3000 --seed 0` in a single session printed the same `q_sha256`.
The table and its `q_sha256` are the same on every machine. `optimum` and `regret` can differ in
the last one or two digits between machines (they come from a linear solve, whose rounding depends
on the numpy build): in Google Colab I got `optimum` 6065.478214693592 and `regret` 633.39493604366.
The full output of that run is in `logs/colab_run_2026-12-10.txt`.

Compare the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning) over seeds
0 … K−1:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |
| `--n-seeds` | seeds for `compare` | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must match the checkpoint; `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply) and, if given, must match.

`evaluate` keys: `days_trained`, `fee`, `seed`, `score` (exact discounted value of the greedy
policy from the starting stock), `optimum` (value iteration), `regret = optimum − score`,
`policy` (order for stock 0 … 10), `q_sha256` (hash of the (11, 11) float64 table, `-inf` for
orders that do not fit).

## Errors

A missing, damaged or truncated checkpoint, a checkpoint of an unknown format version, an argument
that is missing or out of range, and a resume whose settings do not match all end with a one-line
message on standard error and a non-zero exit code (2 for bad arguments, 1 otherwise). No
traceback is shown and `--out` is not written.

```
$ python -m shoplearn evaluate missing.json
error: checkpoint not found: missing.json
$ python -m shoplearn train --fee 200 --days 5 --seed 1 --resume shop.ckpt.json --out x.json
error: --seed 1 does not match the checkpoint (seed = 0)
```

## Layout

```
lab08_core.py            the shop, the three routes and the checks (supplied, unchanged)
shoplearn/learners.py    my three functions from Lab 07
shoplearn/training.py    Trainer: the run_q_learning loop, able to stop and continue
shoplearn/checkpoint.py  JSON checkpoint: save (atomic), load (validated)
shoplearn/cli.py         command line and error handling
tests/                   pytest tests
DESIGN.md                design notes and AI-use declaration
logs/                    output of my run in Google Colab
```
