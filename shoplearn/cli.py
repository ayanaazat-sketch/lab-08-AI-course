"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Every error the user can cause ends with a one-line message on standard error and a non-zero
exit code, never with a traceback: exit code 2 for a bad argument (argparse's convention),
1 for a bad checkpoint or a resume whose settings do not match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence

import numpy as np

from lab08_core import compare_strategies, greedy_policy, run_value_iteration, score_policy

from . import checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, Settings, Trainer


class UsageError(Exception):
    """A request that cannot be carried out (e.g. settings that do not match the checkpoint)."""


# ---- argument types: each one rejects values outside the allowed range ---------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train (or resume training) and save a checkpoint")
    train.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    train.add_argument("--days", type=_int_at_least(1), required=True,
                       help="days to train in this run, >= 1")
    train.add_argument("--seed", type=_int_at_least(0), required=True, help="seed, >= 0")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", help="checkpoint to continue from")
    train.add_argument("--alpha", type=_alpha, help="first step size (default 0.5)")
    train.add_argument("--half-life", type=_half_life,
                       help="step-size half-life in visits (default 50, inf allowed)")
    train.add_argument("--epsilon", type=_epsilon, help="exploration (default 0.2)")

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file", help="checkpoint file")

    compare = sub.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    compare.add_argument("--days", type=_int_at_least(1), required=True,
                         help="days of Q-learning per seed, >= 1")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True,
                         help="number of seeds 0..K-1, >= 2")
    return parser


# ---- commands --------------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    if args.resume is None:
        defaults = Settings(fee=args.fee, seed=args.seed)
        trainer = Trainer(Settings(
            fee=args.fee, seed=args.seed,
            alpha=defaults.alpha if args.alpha is None else args.alpha,
            half_life=defaults.half_life if args.half_life is None else args.half_life,
            epsilon=defaults.epsilon if args.epsilon is None else args.epsilon))
    else:
        trainer = checkpoint.load(args.resume)
        saved = trainer.settings
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half-life": args.half_life, "epsilon": args.epsilon}
        stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
                  "half-life": saved.half_life, "epsilon": saved.epsilon}
        for name, value in given.items():
            if value is not None and value != stored[name]:
                raise UsageError(f"--{name} {value} does not match the checkpoint "
                                 f"({name} = {stored[name]})")
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)
    print(f"trained {args.days} days ({trainer.days_trained} in total), saved {args.out}",
          file=sys.stderr)


def q_sha256(q: np.ndarray) -> str:
    """The hash the README asks for: little-endian float64 bytes of the (11, 11) table."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> None:
    trainer = checkpoint.load(args.file)
    params = trainer.params
    policy = greedy_policy(trainer.q, trainer.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    result = {
        "days_trained": trainer.days_trained,
        "fee": trainer.settings.fee,
        "seed": trainer.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }
    print(json.dumps(result))


def cmd_compare(args: argparse.Namespace) -> None:
    params = Settings(fee=args.fee, seed=0).params()
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": cmp.rows()}))


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the exit code."""
    args = build_parser().parse_args(argv)  # exits with code 2 and a message on bad arguments
    try:
        COMMANDS[args.command](args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # e.g. --out in a folder that does not exist
        print(f"error: {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "), file=sys.stderr)
        return 1
    except Exception as exc:  # last resort: still no traceback for the user
        print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0
