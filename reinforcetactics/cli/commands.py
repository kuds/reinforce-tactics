"""
CLI Commands for Reinforce Tactics.

This module contains the command implementations for different modes:
- evaluate: Model evaluation
- play: Interactive gameplay
- stats: Display training statistics
"""

import traceback
from pathlib import Path

# play_mode returns to the main menu after an unexpected error, but gives up
# after this many failures in a row: an error the menu hits on every attempt
# (no display, a broken first frame) would otherwise loop forever.
MAX_CONSECUTIVE_PLAY_ERRORS = 3


def evaluate_mode(args):
    """Evaluation mode for trained agents."""
    from reinforcetactics.rl.saved_policy import evaluate_saved_policy

    if not args.model:
        raise ValueError("--model is required for evaluation")
    results = evaluate_saved_policy(
        args.model,
        args.episodes,
        map_file=args.map_file,
        opponent=args.opponent,
        render=args.render,
        save_replays=args.save_replays,
        seed=args.seed,
    )
    for i, (outcome, reward, length) in enumerate(zip(results["outcomes"], results["rewards"], results["lengths"]), 1):
        label = {"wins": "WIN", "losses": "LOSS", "draws": "DRAW"}[outcome]
        print(f"Episode {i}: {label} | Reward: {reward:.1f} | Steps: {length}")
    print(
        f"Win rate: {results['win_rate']:.1%} ({results['wins']} wins, {results['losses']} losses, {results['draws']} draws)"
    )
    print(f"Avg reward: {results['avg_reward']:.2f}")


def play_mode(_args):
    """Interactive play mode with GUI."""
    print("\n🎮 Starting Interactive Play Mode...\n")

    try:
        # Import game components to validate they exist
        import pygame

        from reinforcetactics.app.game_loop import (
            load_saved_game,
            managed_display_session,
            start_new_game,
            watch_replay,
        )
        from reinforcetactics.ui.menus import MainMenu
    except ImportError as e:
        print(f"❌ Error importing game components: {e}")
        print("\nMake sure all required modules are in reinforcetactics/")
        return

    # Main game loop - keep one Pygame session alive across menus and matches
    consecutive_errors = 0
    pending_new_game = False
    with managed_display_session():
        while True:
            if not pygame.get_init():
                pygame.init()

            # Any exception from a menu or a session lands here instead of
            # closing the app. Sessions already autosave their replay and a
            # crash save before returning (app.game_loop._run_session); this
            # catches everything else, e.g. a menu bug like the old 1v1v1
            # PlayerConfigMenu crash. KeyboardInterrupt and SystemExit are not
            # Exceptions, so Ctrl+C still quits.
            try:
                menu_result = None
                if pending_new_game:
                    pending_new_game = False
                    main_menu = MainMenu()
                    menu_result = main_menu._new_game()
                    if menu_result is None:
                        if pygame.event.peek(pygame.QUIT):
                            menu_result = {"type": "exit"}
                        else:
                            menu_result = main_menu.run()
                else:
                    menu_result = MainMenu().run()

                if not menu_result or menu_result["type"] == "exit":
                    print("Exiting...")
                    return

                # Handle menu selection
                game_result = None
                if menu_result["type"] == "new_game":
                    game_result = start_new_game(
                        mode=menu_result.get("mode", "1v1"),
                        selected_map=menu_result.get("map"),
                        player_configs=menu_result.get("players"),
                        fog_of_war=menu_result.get("fog_of_war", False),
                        num_players=menu_result.get("num_players"),
                        max_turns=menu_result.get("max_turns"),
                    )
                elif menu_result["type"] == "load_game":
                    # The main menu already let the player pick (and parsed) the
                    # save; don't make them pick it again.
                    game_result = load_saved_game(menu_result.get("save_data"))
                elif menu_result["type"] == "watch_replay":
                    game_result = watch_replay(menu_result.get("replay_path"))
            except Exception:
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_PLAY_ERRORS:
                    print("❌ The game keeps failing; exiting.")
                    raise
                print("❌ Unexpected error; returning to the main menu:")
                traceback.print_exc()
                continue
            consecutive_errors = 0

            # Handle game result
            # - 'quit': Exit completely
            # - 'new_game': Jump directly into the new-game setup flow
            # - anything else ('main_menu', None): return to the main menu
            if game_result == "quit":
                print("Exiting...")
                return
            if game_result == "new_game":
                pending_new_game = True


def stats_mode(_args):
    """Display training statistics."""
    print("\n📊 Training Statistics\n")

    # Check for saved models
    models_dir = Path("models")
    if models_dir.exists():
        models = list(models_dir.glob("*.zip"))
        print(f"Saved models: {len(models)}")
        for model in models[:10]:  # Show first 10
            print(f"  - {model.name}")
        if len(models) > 10:
            print(f"  ... and {len(models) - 10} more")
    else:
        print("No saved models found")

    print()

    # Check for checkpoints
    checkpoint_dir = Path("checkpoints")
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob("*.zip"))
        print(f"Checkpoints: {len(checkpoints)}")
    else:
        print("No checkpoints found")

    print()

    # Check for tensorboard logs
    tb_dir = Path("tensorboard")
    if tb_dir.exists():
        print("Tensorboard logs found")
        print("View with: tensorboard --logdir ./tensorboard/")
    else:
        print("No tensorboard logs found")

    print()
