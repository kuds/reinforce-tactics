# Reinforce Tactics Examples

This page points to the maintained entry points for common Reinforce Tactics workflows.

## Training

Training has one maintained entry point, `scripts/train/train_bootstrap.py`
(start with `--config configs/ppo/maskable_ppo.yaml`; see the main README).
A behaviour-cloning warm start for a curriculum config is built with
`scripts/build_bc_warmstart.py --curriculum-config <config> --scenarios <scenarios>`
(or in the same run, with `train_bootstrap.py --build-bc`).

## More Examples Coming Soon

- Custom bot implementation tutorial
- Multi-player game setup
- Replay analysis tool
