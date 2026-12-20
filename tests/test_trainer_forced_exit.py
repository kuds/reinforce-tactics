"""A trainer that is cut off in the middle of an env step still ends: with worker processes, promptly, with a record.

``SubprocVecEnv.step_wait`` reads its workers' replies one after another. An
exception raised from a signal handler between two of them (a second SIGTERM
to a RunContext trainer, the first to train_bootstrap.py, a notebook's
interrupt) leaves the env "waiting" with some replies already read, and its
``close()`` then waits for those replies again: for good. train_self_play.py
hung there after "send it again to exit now", with no ``run_status.json``.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from reinforcetactics.experiments.run_context import WORKER_EXIT_TIMEOUT, close_resource

pytest.importorskip("stable_baselines3")

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP = "maps/1v1/beginner.csv"


def _env_fns(delays: list[float], *, ignore_sigterm: bool = False):
    """Env constructors whose step takes ``delays[i]`` seconds (local classes: pickled by value for the workers).

    With ``ignore_sigterm`` each worker ignores SIGTERM from the moment its env is built.
    """
    import gymnasium as gym

    class SleepyEnv(gym.Env):
        observation_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def __init__(self, delay: float) -> None:
            self.delay = delay
            if ignore_sigterm:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)

        def reset(self, *, seed=None, options=None):
            return np.zeros(1, np.float32), {}

        def step(self, action):
            time.sleep(self.delay)
            return np.zeros(1, np.float32), 0.0, False, False, {}

    return [lambda delay=delay: SleepyEnv(delay) for delay in delays]


def _ended(processes, within: float = 5.0) -> bool:
    """Whether every process has ended within ``within`` seconds (a forkserver child is reaped a moment after it dies)."""
    deadline = time.monotonic() + within
    while any(p.is_alive() for p in processes) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not any(p.is_alive() for p in processes)


@pytest.fixture
def cut_off_mid_step():
    """A SubprocVecEnv (under a VecMonitor) left where a signal handler's SystemExit leaves it: one reply read, one due."""
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    vec_env = SubprocVecEnv(_env_fns([0.0, 30.0]))
    processes = list(vec_env.processes)
    monitored = VecMonitor(vec_env)

    def leave(signum, frame):
        raise SystemExit(128 + signal.SIGTERM)

    previous = signal.signal(signal.SIGALRM, leave)
    try:
        monitored.reset()
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        with pytest.raises(SystemExit):
            monitored.step(np.zeros(2, dtype=int))
        assert vec_env.waiting  # close() would now read both pipes again, and the first has nothing left
        yield monitored, processes
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        for process in processes:
            if process.is_alive():
                process.kill()


def test_a_forced_close_ends_the_workers_of_an_env_cut_off_mid_step(cut_off_mid_step):
    env, workers = cut_off_mid_step
    assert len(workers) == 2 and all(p.is_alive() for p in workers)

    started = time.monotonic()
    close_resource(env, "the training envs", forced=True)

    assert time.monotonic() - started < 5.0
    assert _ended(workers)


def test_workers_that_ignore_sigterm_are_killed_and_reaped_before_close_returns():
    """They used to be killed and left: still alive when close_resource() returned, reaped by the forkserver later."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    vec_env = SubprocVecEnv(_env_fns([0.0, 0.0], ignore_sigterm=True))
    workers = list(vec_env.processes)
    try:
        vec_env.reset()  # the envs are built: from here the workers ignore SIGTERM
        started = time.monotonic()
        close_resource(vec_env, "the training envs", forced=True)

        assert time.monotonic() - started < 3 * WORKER_EXIT_TIMEOUT
        assert [p.is_alive() for p in workers] == [False, False]
        assert [p.exitcode for p in workers] == [-signal.SIGKILL, -signal.SIGKILL]  # SIGTERM did not end them
    finally:
        for process in workers:
            if process.is_alive():
                process.kill()


def test_the_curriculum_runner_ends_them_too_while_an_interrupt_unwinds(cut_off_mid_step):
    """train_bootstrap.py turns the first SIGTERM into SystemExit; run_curriculum closes its envs in a finally."""
    from reinforcetactics.rl import bootstrap

    env, workers = cut_off_mid_step
    started = time.monotonic()
    with pytest.raises(SystemExit):
        try:
            raise SystemExit(143)
        finally:
            bootstrap._close_stage_env(env, "starter")

    assert time.monotonic() - started < 5.0
    assert _ended(workers)


def test_the_curriculum_runner_closes_a_finished_stages_envs_as_before():
    from reinforcetactics.rl import bootstrap

    class Env:
        def __init__(self) -> None:
            self.processes = [object()]
            self.closed = False

        def close(self) -> None:
            self.closed = True

    env = Env()
    bootstrap._close_stage_env(env, "starter")
    assert env.closed
    bootstrap._close_stage_env(object(), "starter")  # nothing to close


# A trainer as RunContext expects one, cut to what matters here: worker
# processes, a step the second signal lands in (worker 1 answers 0.2 s after
# worker 0), and the envs closed through the run in a finally block.
_STEPPING_TRAINER = """
import sys, time
import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from reinforcetactics.experiments.run_context import RunContext


class SleepyEnv(gym.Env):
    observation_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, delay):
        self.delay = delay

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, np.float32), {}

    def step(self, action):
        time.sleep(self.delay)
        return np.zeros(1, np.float32), 0.0, False, False, {}


if __name__ == "__main__":
    run = RunContext(sys.argv[1], trainer="stepping.py", log_name=None)
    with run:
        vec_env = VecMonitor(SubprocVecEnv([lambda: SleepyEnv(0.0), lambda: SleepyEnv(0.2)]))
        try:
            vec_env.reset()
            print("stepping", flush=True)
            while True:  # stuck before its safe point: only the second signal ends it
                vec_env.step(np.zeros(2, dtype=int))
        finally:
            run.close(vec_env, "the training envs")
    sys.exit(run.exit_code)
"""


_STOP_NOTE = re.compile(r"received (SIG[A-Z]+): stopping at the next safe point")
_EXIT_NOTE = re.compile(r"received (SIG[A-Z]+): exiting now")


def _forcing_signal(transcript: str) -> signal.Signals:
    """The signal that forced the exit: of SIGINT and SIGTERM sent together, the one the run handled second.

    The order is not fixed. The kernel can hand each signal to a different
    thread of the process, so Python can record SIGTERM before SIGINT. The
    first signal's stop note can be missing too: a second signal handled while
    the first handler is still running exits from inside it, before the note.
    """
    exits = _EXIT_NOTE.findall(transcript)
    assert len(exits) == 1, transcript[-2000:]
    forcing = signal.Signals[exits[0]]
    assert forcing in (signal.SIGINT, signal.SIGTERM), transcript[-2000:]
    first = signal.SIGTERM if forcing == signal.SIGINT else signal.SIGINT
    assert _STOP_NOTE.findall(transcript) in ([], [first.name]), transcript[-2000:]
    return forcing


def test_a_second_signal_ends_a_run_whose_workers_are_mid_step(tmp_path):
    """The same hang as the trainer's below, in a few seconds: close() read worker 0's pipe again, for good."""
    script = tmp_path / "stepping.py"
    script.write_text(_STEPPING_TRAINER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    process = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "run")],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None and process.stdout.readline().strip() == "stepping"
        time.sleep(0.5)
        # Two different signals at once (two of a kind would merge into one); the first one handled is the stop request.
        process.send_signal(signal.SIGINT)
        process.send_signal(signal.SIGTERM)
        started = time.monotonic()
        _, stderr = process.communicate(timeout=20.0)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    forcing = _forcing_signal(stderr)
    assert process.returncode == 128 + forcing, stderr
    assert time.monotonic() - started < 10.0  # about 1 s: terminate, join (at most WORKER_EXIT_TIMEOUT), leave
    # Ended by closing its envs, not by the forced-exit limit (FORCED_EXIT_TIMEOUT), which is what an
    # ordinary close() came down to: it waited on worker 0's pipe until the limit ended the process.
    assert "still unwinding" not in stderr
    status = json.loads((tmp_path / "run" / "run_status.json").read_text(encoding="utf-8"))
    assert (status["status"], status["forced"], status["exit_code"]) == ("interrupted", True, 128 + forcing)
    assert status["signal"] == {"number": int(forcing), "name": forcing.name}


def _wait_for(path_exists, process: subprocess.Popen, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while not path_exists():
        assert process.poll() is None, f"the trainer exited early with {process.returncode}"
        assert time.monotonic() < deadline, "the trainer did not start training in time"
        time.sleep(0.05)


@pytest.mark.slow  # 12 s and more: a real trainer start, workers included
def test_a_second_signal_ends_a_self_play_run_with_subprocess_workers(tmp_path):
    """Most such runs hung in ``SubprocVecEnv.close()`` until SIGKILL, leaving config.json and nothing else."""
    pytest.importorskip("sb3_contrib")
    log_dir = tmp_path / "logs"
    command = [
        sys.executable, "scripts/train/train_self_play.py", "--map-file", MAP, "--max-turns", "20", "--n-envs", "2",
        "--subprocess", "--total-timesteps", "400000", "--n-steps", "64", "--batch-size", "64", "--n-epochs", "1",
        "--eval-freq", "100000", "--checkpoint-freq", "100000", "--device", "cpu", "--torch-threads", "1", "--seed", "3",
        "--no-progress-bar", "--log-dir", str(log_dir),
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SDL_VIDEODRIVER": "dummy"}
    with (tmp_path / "trainer.log").open("w") as output:
        process = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            # SB3 opens the TensorBoard file when learn() starts: the workers are stepping from here on.
            _wait_for(lambda: any(log_dir.glob("*/tensorboard/*/events.*")), process, 120.0)
            time.sleep(1.0)
            # Two different signals at once (two of a kind would merge into one); the first one handled is the stop request.
            process.send_signal(signal.SIGINT)
            process.send_signal(signal.SIGTERM)
            returncode = process.wait(timeout=15.0)  # hung here
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    transcript = (tmp_path / "trainer.log").read_text(encoding="utf-8", errors="replace")
    forcing = _forcing_signal(transcript)
    assert returncode == 128 + forcing, transcript[-2000:]
    assert "still unwinding" not in transcript  # ended by closing its envs, not by the time limit
    (run_dir,) = log_dir.iterdir()
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert (status["status"], status["forced"], status["exit_code"]) == ("interrupted", True, 128 + forcing)
    assert status["signal"] == {"number": int(forcing), "name": forcing.name}
    assert not (run_dir / "final_model.zip").exists()
