"""The part that remembers: training in several sessions equals training once."""

import numpy as np
import pytest

from lab08_core import run_q_learning
from shoplearn import checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, Trainer


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table of lab08_core.run_q_learning, recovered by wrapping my update."""
    tables = []

    def recording_update(q, *args):
        q_update(q, *args)
        tables[:] = [q]

    run_q_learning(settings.params(), GAMMA, days, settings.seed, epsilon_greedy,
                   recording_update, settings.alpha, settings.half_life, settings.epsilon)
    return tables[0]


@pytest.mark.parametrize("settings", [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.1),
])
def test_one_session_equals_run_q_learning(settings):
    trainer = Trainer(settings)
    trainer.train(450)
    assert np.array_equal(trainer.q, reference_q(settings, 450))


# 100 and 200 end exactly on an episode boundary; 1 and 99 just before one.
@pytest.mark.parametrize("a,b", [(1, 349), (99, 1), (100, 100), (200, 57), (137, 263)])
def test_resume_through_file_is_bit_identical(tmp_path, a, b):
    settings = Settings(fee=200, seed=3)
    once = Trainer(settings)
    once.train(a + b)

    first = Trainer(settings)
    first.train(a)
    path = tmp_path / "ck.json"
    checkpoint.save(first, path)
    second = checkpoint.load(path)
    second.train(b)

    assert second.days_trained == a + b
    assert np.array_equal(second.q, once.q)       # same values, same -inf cells
    assert np.array_equal(second.visits, once.visits)


def test_three_sessions_equal_one(tmp_path):
    settings = Settings(fee=50, seed=11, epsilon=0.3)
    once = Trainer(settings)
    once.train(300)
    path = tmp_path / "ck.json"
    t = Trainer(settings)
    for days in (120, 80, 100):
        t.train(days)
        checkpoint.save(t, path)
        t = checkpoint.load(path)
    assert np.array_equal(t.q, once.q)


def test_resume_does_not_replay(tmp_path, monkeypatch):
    """Resuming for B days must step the shop B times, not A + B times."""
    settings = Settings(fee=0, seed=1)
    t = Trainer(settings)
    t.train(500)
    path = tmp_path / "ck.json"
    checkpoint.save(t, path)
    loaded = checkpoint.load(path)
    calls = []
    original_step = loaded.env.step
    monkeypatch.setattr(loaded.env, "step", lambda a: calls.append(a) or original_step(a))
    loaded.train(10)
    assert len(calls) == 10


def test_checkpoint_round_trip_keeps_everything(tmp_path):
    t = Trainer(Settings(fee=100, seed=5, half_life=float("inf")))
    t.train(250)
    path = tmp_path / "ck.json"
    checkpoint.save(t, path)
    u = checkpoint.load(path)
    assert u.settings == t.settings
    assert u.state == t.state and u.days_trained == t.days_trained
    assert u.env.get_state() == t.env.get_state()
    assert u.agent_rng.bit_generator.state == t.agent_rng.bit_generator.state
