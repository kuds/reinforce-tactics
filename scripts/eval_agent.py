"""
Evaluation script for trained agents.

The match settings come from the training record next to the checkpoint.
When there is none, or it cannot be applied as recorded, a WARNING says what
was assumed and the result's ``settings`` (written by ``--output``) holds the
details: supply ``--map-file`` / ``--opponent`` or evaluate from the run dir.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from reinforcetactics import logsetup
from reinforcetactics.game.bot_registry import accepted_names
from reinforcetactics.rl.saved_policy import evaluate_saved_policy


def evaluate_agent(
    model_path: str,
    n_episodes: int = 100,
    opponent: str | None = None,
    render: bool = False,
    save_replays: bool = False,
    map_file: str | None = None,
    seed: int | None = None,
    *,
    deterministic: bool = True,
    seats: list[int] | None = None,
    output: Path | None = None,
):
    """Evaluate a saved policy with the checkpoint's action and observation contracts."""
    result = evaluate_saved_policy(
        model_path,
        n_episodes,
        opponent=opponent,
        map_file=map_file,
        render=render,
        save_replays=save_replays,
        seed=seed,
        deterministic=deterministic,
        seats=seats,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, default=str) + "\n")
    print(f"Episodes: {result['episodes']} | wins {result['wins']} | losses {result['losses']} | draws {result['draws']}")
    print(f"Win rate: {result['win_rate']:.1%} | avg reward: {result['avg_reward']:.2f} ± {result['std_reward']:.2f}")
    print(f"Avg length: {result['avg_length']:.1f} steps | invalid actions per episode: {result['avg_invalid']:.1f}")
    return result


def compare_agents(
    model_paths: list,
    n_episodes: int = 100,
    opponent: str | None = None,
    map_file: str | None = None,
    seed: int | None = None,
    *,
    render: bool = False,
    save_replays: bool = False,
    deterministic: bool = True,
    seats: list[int] | None = None,
    output: Path | None = None,
):
    """Compare multiple agents."""
    print(f"\n{'=' * 60}")
    print(f"Comparing {len(model_paths)} Agents")
    print(f"{'=' * 60}\n")

    results = []
    for model_path in model_paths:
        result = evaluate_agent(
            model_path,
            n_episodes,
            opponent,
            render=render,
            save_replays=save_replays,
            map_file=map_file,
            seed=seed,
            deterministic=deterministic,
            seats=seats,
            output=output,
        )
        results.append(result)

    # Create comparison table
    df = pd.DataFrame(
        [
            {
                "Model": Path(r["model_path"]).stem,
                "Map": r["map_file"],
                "Opponent": r["opponent"],
                "Opponent settings": json.dumps(r["opponent_kwargs"], sort_keys=True),
                "Win Rate": f"{r['win_rate'] * 100:.1f}%",
                "Avg Reward": f"{r['avg_reward']:.2f}",
                "Avg Length": f"{r['avg_length']:.1f}",
                "Avg Invalid": f"{r['avg_invalid']:.1f}",
            }
            for r in results
        ]
    )

    print("\n" + "=" * 60)
    print("📊 Comparison Results")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60 + "\n")

    return results


def _checkpoint_sort_key(path: Path) -> tuple[tuple[int, int | str], ...]:
    """Natural numeric sort key so ``ckpt_50000.zip`` precedes ``ckpt_100000.zip``."""
    import re

    parts = re.split(r"(\d+)", path.name)
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained RL agents")

    parser.add_argument("--model", type=str, required=True, help="Path to trained model (or directory for comparison)")
    parser.add_argument("--n-episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument(
        "--opponent", type=str, default=None, choices=accepted_names(), help="Scripted opponent (bot registry name)"
    )
    parser.add_argument("--map-file", help="Map CSV to evaluate on (defaults to the training record)")
    parser.add_argument("--seed", type=int, default=0, help="First evaluation episode seed (default 0)")
    parser.add_argument(
        "--stochastic", action="store_true", help="Sample actions from the policy instead of taking its argmax"
    )
    parser.add_argument(
        "--seats",
        type=int,
        nargs="+",
        choices=(1, 2),
        help="Seats to play, --n-episodes in each (default: the seat of the training record)",
    )
    parser.add_argument(
        "--output", type=Path, help="Append each model's full result, with its settings report, as a JSON line"
    )
    parser.add_argument("--render", action="store_true", help="Render episodes")
    parser.add_argument("--save-replays", action="store_true", help="Save game replays")
    parser.add_argument("--compare", action="store_true", help="Compare multiple models in directory")
    logsetup.add_log_level_argument(parser)

    args = parser.parse_args(argv)
    logsetup.configure_logging(args.log_level, default="WARNING", log_file=False)
    options = {"deterministic": not args.stochastic, "seats": args.seats, "output": args.output}

    if args.compare:
        # Compare all models in directory
        model_dir = Path(args.model)
        if not model_dir.is_dir():
            print(f"Error: {model_dir} is not a directory")
            return 2

        model_paths = sorted(model_dir.glob("*.zip"), key=_checkpoint_sort_key)
        if not model_paths:
            print(f"No .zip models found in {model_dir}")
            return 2

        compare_agents(
            model_paths,
            args.n_episodes,
            args.opponent,
            args.map_file,
            args.seed,
            render=args.render,
            save_replays=args.save_replays,
            **options,
        )
    else:
        # Evaluate single model
        evaluate_agent(
            args.model, args.n_episodes, args.opponent, args.render, args.save_replays, args.map_file, args.seed, **options
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
