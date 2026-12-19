---
sidebar_position: 1
id: intro
title: Welcome to Reinforce Tactics
slug: /
---

# Welcome to Reinforce Tactics

![Reinforce Tactics Logo](/img/logo.svg)

**Reinforce Tactics** is a modular turn-based strategy game built specifically for reinforcement learning research and experimentation. This project combines classic tactical gameplay with modern RL capabilities, providing a rich environment for developing and testing reinforcement learning algorithms.

## 🎮 What is Reinforce Tactics?

Reinforce Tactics is a 2D turn-based strategy game featuring:

- **Turn-based tactical gameplay** with multiple unit types
- **8 unit types**: Warrior, Mage, Cleric, Archer, Knight, Rogue, Sorcerer, and Barbarian (each with unique abilities)
- **Combat system** with attacks, counter-attacks, paralysis, and healing
- **Economic system** with income from controlled structures
- **Structure capture**: Towers, Buildings, and Headquarters
- **Save/Load system** for continuing games
- **Replay system** for watching past games
- **AI opponents**: SimpleBot, MediumBot, AdvancedBot, MasterBot, and LLM-powered bots (GPT, Claude, Gemini)
- **Full Gymnasium integration** for RL training
- **Headless mode** for fast training without rendering
- **Multiple training algorithms**: a MaskablePPO curriculum via Stable-Baselines3 (sb3-contrib), AlphaZero with MCTS, Feudal RL, and Behavior Cloning warm-start (for MaskablePPO)
- **Curriculum training**: MixedBot bridges scripted-bot difficulty tiers (e.g. simple → medium → advanced) for staged opponent progression
- **Action masking**: MaskablePPO and legal-action masking across all bot types
- **Self-play**: Train agents against copies of themselves
- **Fog of War**: Radius-based vision with terrain bonuses, remembered structures and ambushes
- **Map Editor**: In-game editor for creating and modifying maps
- **Multi-player modes**: 1v1, 1v1v1 (free-for-all), and 2v2 (team) maps
- **Tournament system**: Round-robin tournaments with ELO ratings and Docker support
- **Sprite animations**: Per-team palette swapping and movement path transitions
- **Multi-language**: English, Korean, Spanish, French, Chinese
- **Docker support** for easy deployment

## 🤖 Why Reinforce Tactics?

This project is designed to be:

- **Research-Friendly**: Modular architecture makes it easy to extend and customize
- **RL-Ready**: Standard Gymnasium interface for seamless integration with RL libraries
- **Educational**: Clear code structure perfect for learning RL and game development
- **Performant**: Headless mode enables fast training without rendering overhead

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kuds/reinforce-tactics.git
cd reinforce-tactics

# Basic Installation (core + RL dependencies)
pip install .

# With GUI support
pip install ".[gui]"

# With LLM bot support
pip install ".[llm]"

# Full Installation (all extras)
pip install ".[all]"
```

### Play the Game

```bash
python main.py --mode play
```

For a first match, choose **New Game**, then **1v1** and **Beginner**. To start with armies already on the board, choose **Load Game** and open a bundled scenario such as **Cavalry Charge**. [Browse the maps and scenarios](./maps.mdx).

To save and leave a match, open the pause menu, choose **Quit**, then **Save & Quit**. Press **Enter** at the filename prompt to save and exit. Pressing **Escape** there returns you to the match.

### Train an RL Agent

```bash
# MaskablePPO starter: one curriculum stage (SimpleBot on the 6x6 starter map)
python scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml --strict --output-dir runs/maskable_ppo_starter

# Play the trained policy against the opponent its run recorded
python main.py --mode evaluate --model runs/maskable_ppo_starter/final_model.zip --episodes 10
```

`main.py` has no train mode. For a different single opponent or map, copy the starter config and change its stage.

### Use as Gymnasium Environment

```python
from reinforcetactics.rl.gym_env import StrategyGameEnv

# Create environment
env = StrategyGameEnv(map_file="maps/1v1/beginner.csv", opponent="bot", render_mode=None)

# Standard Gym API
obs, info = env.reset()
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
```

## 📚 Documentation Structure

This documentation is organized into several sections:

- **Getting Started** (this page): Overview and quick start guide
- **Game Mechanics**: Units, combat system, structures, and terrain
- **Bot Tournaments**: Official tournament results and analysis
- **Maps**: Available maps with previews and descriptions
- **Tournament System**: Technical guide for running tournaments
- **Implementation Status**: Current state of the project and completed features

## 🔗 Useful Links

- [GitHub Repository](https://github.com/kuds/reinforce-tactics)
- [Main README](https://github.com/kuds/reinforce-tactics#readme)
- [Issues](https://github.com/kuds/reinforce-tactics/issues)
- [License (Apache 2.0)](https://github.com/kuds/reinforce-tactics/blob/main/LICENSE)

## 💡 Contributing

Contributions are welcome! Whether you're interested in:
- Improving RL algorithms
- Adding new unit types or game mechanics
- Enhancing documentation
- Fixing bugs

Feel free to open issues or submit pull requests on GitHub.

## 📜 License

This project is licensed under the Apache License 2.0 - feel free to use and modify!
