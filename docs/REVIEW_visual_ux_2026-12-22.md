# Visual and usability review of the pygame client

**Date:** 2026-12-22, at `2549c7b`
**Scope:** playing a match, watching replays (and exported video), the pygame window and event handling, the eight unit types, and the menus. It looks for bugs a player can see and for quality-of-life and UI improvements.
**Status:** the [eight small fixes](#eight-small-fixes-done) were made on 2026-12-22, straight after this review, each with tests. Everything else is open. The text and pictures below describe the game as it was at `2549c7b`.
**Previous review:** [REVIEW_visual_style_2026-09-27.md](REVIEW_visual_style_2026-09-27.md) compared the look with classic handheld tactics games. Most of it has shipped: pixel art by default, walk animation, camera and zoom, the side panel, damage numbers, the combat forecast and the turn banner. This review starts from there.

## Summary

Yes, there is a lot of room for improvement, and the biggest gains are cheap. The art, the forecast card and the side panel are good. What lets them down is mostly small defects that hide information the game already has.

1. **Enemy units are drawn grey on your turn**, because the "already acted" style is applied to every player. Against bots that is the whole enemy army, on every turn.
2. **Units walk backwards** when they move left or right.
3. **An attack with one possible target happens at once**, with no forecast, even if the counter-attack kills you.
4. **Enemy turns and replays do not show what happened.** Enemy attacks get no screen time of their own. Replays show no walks, hits or damage numbers.
5. **The game never shows its controls or how to win** inside the window. Both are only in the terminal, the README and the docs site.
6. **Three things fail outright:** Fullscreen drops you back to the menu (seen on Linux/X11), the map editor won't save changes to 17 of the 25 bundled maps, and evaluation replays never appear in Watch Replay.

| Priority | Issues | Meaning |
|---|---:|---|
| High | 13 | Breaks a feature, or hides something needed on most turns |
| Medium | 38 | Slows or misleads the player, with a way round it |
| Low | 13 | Polish |

**The [eight small fixes](#eight-small-fixes-done) came first and are done.** They cover seven of the 13 high-priority issues.

## Before and after

The right-hand pictures are throwaway prototypes drawn on top of the real client, to show what is possible with the art and data already in the repo. They are not finished designs.

**The board on your turn.** Enemies keep their team colour, full health bars are hidden, and owned structures carry a flag.

![Board now and with the prototype changes](images/visual_review_2026-12/board_before_after.png)

**Selecting a unit.** Blue tiles are where it can move and red tiles are what it could attack from there, both drawn under the sprites. The empty panel shows income, each player's totals, units still to act and a unit card.

![Selection now and with the prototype changes](images/visual_review_2026-12/select_before_after.png)

**The same moment in a replay.** The attack is drawn on the board, described in full and logged, and the scrub bar is full width with turn and attack marks.

![Replay now and with the prototype changes](images/visual_review_2026-12/replay_before_after.png)

## Eight small fixes, done

| Issue | What changed | Where |
|---|---|---|
| `play-1` Enemies drawn grey | Only units of the player to move can look "already acted", as sprites or letters, and none once the game is over. | `ui/renderer.py` |
| `unit-1` Units walk backwards | The sideways frames are mapped to `move_right` and mirrored for `move_left`. | `ui/assets.py` |
| `play-2` No forecast for a single target | Every targeted action is aimed first. With one target, the forecast card shows without hovering, clear of both units, and names the keys: Enter (or a click on the target) confirms, Esc goes back. Space does not end the turn while that target is waiting, and a double click on the action only starts the aiming. | `app/action_executor.py`, `app/input_handler.py`, `app/game_loop.py`, `ui/renderer.py` |
| `play-3` Can't walk onto your own building | If the selected unit can legally reach the tile it walks there; otherwise the shop opens. | `app/input_handler.py` |
| `app-1` Fullscreen crash | A resize in fullscreen keeps the surface SDL made instead of calling `set_mode`. | `ui/renderer.py` |
| `menu-1` Editor refuses to save | The 20×20 minimum applies to new maps only. | `ui/menus/map_editor/map_editor.py` |
| `replay-3` Evaluation replays missing | Replays are recognised by content as well as by name. | `ui/menus/save_load/replay_selection_menu.py` |
| `play-7` "Flank +25%" is wrong | The charge and flank labels come from the rules. The fixed income and unit names in `play-7` are still open. | `ui/renderer.py` |

Three things to know about them:

- `play-2` costs one more key press or click per action with a single target. That applies to heals and buffs as well as attacks.
- After `play-3`, clicking a building that the selected unit can reach moves the unit. To shop there instead, take the move back with Escape and click again. A plain way to deselect (`play-9`) would remove that detour.
- `menu-1` also affected players' own maps: saving strips the ocean border, so a new 20×20 map could be smaller than 20×20 when reopened.

## High-priority issues

Paths below are relative to `reinforcetactics/`. Effort: **S** is a change to a function or two, **M** touches several files or adds new UI, **L** needs new art or restructuring.

### Playing

**`play-1` Every enemy unit is grey on your turn (S, done).** In five bot games, 6,014 of 6,014 units belonging to the player not on turn were drawn in the "already acted" style. Only a 2 px stripe under the unit still shows its team, at about 1.4:1 contrast on grass, and your own finished units look the same as enemies. Replays and exported videos have the same fault for 40-95% of waiting units. In a two-human game, units the opponent didn't use stay coloured.

**`play-2` A single-target attack skips the forecast (S, done).** With two targets you get the forecast card. With one, choosing Attack commits immediately. In bot games 65-72% of attacks had exactly one legal target, so the card is missing most of the time, including when the counter-attack is lethal.

**`play-3` You can't move a unit onto your own empty building (S, done).** The tile is highlighted as reachable, but clicking it opens the shop and the unit stays put. That makes it hard to block or defend a building. It was listed in September as `pygame-7` and is still open.

**`play-4` Enemy attacks get no screen time (M).** Only walks make the game wait. An attack's damage number appears just as the next unit starts walking, a killed unit vanishes in the same frame, and two hits on one tile print over each other. In one sample, 75 of 192 enemy attacks, captures and spells shared a frame with another. Purchases have no cue at all. Fix: add an action listener beside `GameState.move_listeners`, called from `record_action`, hold about 300-500 ms per visible action, and add an enemy speed setting.

![Twelve frames of one enemy turn](images/visual_review_2026-12/enemy_turn_frames.png)

*One staged enemy turn. By 524 ms the Warrior is gone, two "-8" labels overlap, and the next attacker is already walking.*

**`play-5` Nothing shows attack or threat range (M).** Holding right-click highlights only enemies that can already be hit from where the unit stands, so it is often blank. The docs describe it that way, so this is a design change rather than a bug. Nothing shows where a unit could attack after moving, or how far an enemy could reach. 13-16% of highlighted move tiles are occupied by friends and can't be chosen, and the highlight is drawn over the units. Fix: use `get_move_destinations` for the move tiles, add the attack fringe from `Unit.get_attack_range`, draw both under the sprites, and use the same set for right-click on an enemy. Under fog, compute it only from what the viewing player can see.

### Units

**`unit-1` All eight units walk backwards (S, done).** The frames mapped to `move_left` face right on every sheet, and `move_right` is their mirror image. Up and down are correct. Each frame also lasts as long as crossing a whole tile, so no walk completes its eight frames and units seem to slide. About 0.03 s per frame would fix that; this second part was not tried.

![Walk frames by direction](images/visual_review_2026-12/walk_directions.png)

*Top row: frames shown when moving left. Bottom row: frames shown when moving right.*

### Replays

**`replay-1` Replays leave out the action (M).** Units teleport, and an attack is only a change in a health bar. There are no walks, hit flashes, damage numbers or turn banner, although each record already holds the units, positions, damage and counter-attack. Fix: call the renderer's existing `emit_action_feedback`, `queue_movement_path_animation` and `show_turn_banner` from `ReplayPlayer`. Playback doesn't trigger `move_listeners`, so walking paths have to be worked out from the recorded start and end.

**`replay-2` The replay controls fall off a laptop screen (M).** For 24 of the 25 bundled maps the window is 780×868, and it can't be resized. On a 1366×768 display every button and the scrub bar are off-screen. Keyboard shortcuts still work, but they are only listed in tooltips on those hidden buttons. A trial with a resizable window and a height limit kept the controls visible.

![Replay viewer on a 1366×768 display](images/visual_review_2026-12/replay_1366x768.png)

**`replay-3` Evaluation replays never appear in Watch Replay (S, done).** They are saved to `replays/` as `evaluation_*.json` or `episode_*.json`, and the list only accepts names containing `replay` or `game_`. There is also no command-line option to open a replay by path. A `--replay PATH` option and support for run folders would help anyone studying a trained agent.

### Window and app

**`app-1` Turning on Fullscreen crashes every game (S, done).** On Linux/X11 the game returns to the main menu before drawing a frame, with an `OverflowError` from `Renderer.handle_resize`, and the saved setting makes it repeat. The bad flag value is in shared code. Whether Windows or macOS sends the resize event that triggers it was not tested.

### Menus

**`menu-1` The map editor won't save most bundled maps (S, done).** It opens all 25, but 17 are smaller than 20×20 and are refused by both Save and Save As, so the edits are lost. With the size rule limited to new maps, 24 of 25 pass. Tower Rush would still be refused, because it ships with more than one headquarters per player and the editor insists on exactly one. `docs/MAP_EDITOR.md` states the 20×20 rule and needs the same edit.

![Editor refusing to save Crossroads](images/visual_review_2026-12/editor_refuses_save.png)

**`menu-2` The match cuts straight to Game Over (S).** The result screen opened 14-16 ms after the final blow, one frame later, and it doesn't say why the game ended. `GameState.end_reason` already knows. Fix: hold the board for about a second, then show "Victory" or "Defeat" with the reason.

**`menu-3` Controls and win conditions are never shown (S for a controls screen, M with rules and hints).** Selecting, right-click preview, Tab, Space, zoom and pan are printed to the terminal only. Fix: a Controls and How to Play screen from the main menu, the pause menu and F1, plus a few hints in a first match. The eight scenario saves that ship with the game would make good lessons.

## Medium-priority issues

### Playing

| Issue | What happens | Suggested change | Effort |
|---|---|---|---|
| `play-6` | The paralysis badge reads "P2", the same label used for Player 2, and its frame hides the team stripe. The forecast says 2 turns while the badge then says 3. | Use an icon plus turns still to be lost, from one shared helper. | S |
| `play-7` (label done) | The forecast says "Flank +25%" but the rule is +50%. Income and unit names are also fixed text, so they are wrong in games with custom rules. | Read all of them from the rules and the game state. | S |
| `play-8` | One press of Space ends the turn, even while choosing a target. A confirmation exists but is off by default. | Turn `game.confirm_end_turn` on by default and ignore Space during targeting. | S |
| `play-9` | A selected unit can't simply be deselected: Esc opens Pause, and clicking elsewhere does nothing. | Let Esc and right-click on empty ground step back first. A code comment says right-click was changed on purpose, so check that first. | S |
| `play-10` | Tab selects a unit, then the keyboard has nothing to offer: no key opens its menu or steps through targets. | Enter opens the menu; Tab or arrows choose the target; Enter confirms. | M |
| `play-11` | Every game opens at 1× zoom, so 6×6 maps fill 6% of the board area although 3× fits. When zoomed in, the camera doesn't follow enemy moves. | Open at the largest zoom that fits, remember the player's choice, and follow visible enemy actions. | M |
| `play-12` | The side panel shows player, gold and turn, and leaves over half its height empty. The floating unit card covers three to six nearby units in a crowded fight. | Add income per turn, units still to act, a row per player and a docked unit card. | M |
| `play-13` | At 1× a building shows about 26 owner-coloured pixels, partly covered by a health bar that is nearly always full. | Hide full health bars and add a flag or stronger tint. | S |
| `play-14` | Capture gives no turn estimate, and leaving a half-taken structure resets it without warning. | Label the action "Capture - 2 turns" and warn before leaving. | S |
| `play-15` | In 2v2 nothing says who your ally is. | Group the panel rows by team and add "ally" to the unit card. | S |
| `play-16` | In colour-blindness simulations, red blends into grass and Players 3 and 4 look alike. Red against blue stays clear. | Add a colour-blind palette and a shape per player. | M |

![Opening zoom and the zoom that fits](images/visual_review_2026-12/small_map_zoom.png)

*A 6×6 map as it opens (left) and at the zoom that fits (right).*

![Paralysis badges](images/visual_review_2026-12/paralysis_badge.png)

*Eight paralysed units, alternating between Player 1 and Player 2. All read "P2".*

![Forecast card with the wrong flank label](images/visual_review_2026-12/forecast_flank.png)

*The damage figure is right (9 with the flank bonus, 6 without). Only the label is wrong.*

### Unit types

| Issue | What happens | Suggested change | Effort |
|---|---|---|---|
| `unit-2` | The Barbarian is almost the same on every team (0.4% of its pixels change), and the Cleric and Knight are close behind (5-6%). | Draw a larger team-coloured base that scales with zoom, then recolour some cloth on those three sheets. | M |
| `unit-3` | The game never states attack ranges, the Archer's blind spot, what triggers a charge, or how abilities and cooldowns work. | Build one rules table from `rules.py` and show it in the shop, the unit card and a unit reference page. | M |
| `unit-4` | The shop cuts off Movement for the Mage and Sorcerer, and Vision for every unit under fog. Icons are tiny, and two rows can be highlighted at once. | Give the focused unit a proper detail panel and larger icons. | S |
| `unit-5` | "Disable Animations" turns every sprite into a letter, and letters don't show who owns the unit. | Draw the first idle frame instead, and put a team colour behind letters. | S |

![The eight units in four team colours](images/visual_review_2026-12/units_by_team.png)

*The Barbarian (far right), Knight (fifth) and Cleric (third) rely on the thin stripe.*

![Purchase menu](images/visual_review_2026-12/shop.png)

*Warrior is selected and Rogue is hovered, so both are highlighted. Range and abilities aren't shown.*

### Replays

| Issue | What happens | Suggested change | Effort |
|---|---|---|---|
| `replay-4` | The list calls every scripted bot "Bot" and every trained agent "Rl". After a 336-game tournament every row looked alike. The names are in the files. Evaluation replays, listed since `replay-3`, all read "Player 1 vs Player 2" on "Random Map", whatever map was played: those files don't record the players or the map. | Return the stored name in `get_player_display_name` (`ui/menus/save_load/utils.py`). Existing replays are fixed too. For evaluation replays, `StrategyGameEnv` (`rl/gym_env.py`) should pass `map_file` to both `GameSetup` calls and record who played; that helps new files only. | S |
| `replay-5` | The action line says "P1 attacks" or "P1 creates W", without the unit, target or damage. With 3-4 players it is cut off. | Use the recorded fields and give the line its own row. | S |
| `replay-6` | The winner's name is green from the first frame. The end says only "Replay finished!", and Play does nothing there. | Use team colours, show a result card, and let Play restart. | S |
| `replay-7` | The replay viewer has no zoom or pan. | Open at the zoom that fits and connect the existing wheel and drag controls. | S |
| `replay-8` | The scrub bar is 125 px wide with no marks or hover text. 10× plays no faster than 8×. | Use a full-width bar with turn, kill and capture marks. Add Home and End, and held arrow keys. | M |
| `replay-9` | Only one player's gold is visible at a time, and nothing compares the sides over time. | Add a card per player and a small army-value graph. | M |
| `replay-10` | Video export can't be cancelled. Pressing Esc during it closes the viewer once the export ends. | Let Esc cancel, and show the time left. | S |
| `replay-11` | Exported videos have no player names, action text or score, and every action lasts the same quarter second. | Add a caption strip and hold longer on attacks and captures. | M |
| `replay-12` | The list has no sort, filter, search or delete, and leaving a replay returns to the main menu. | Add them, and return to the same row. | M |

![Replay list](images/visual_review_2026-12/replay_list.png)

*Every row reads "Bot vs Bot", although the files name the bots.*

### Window and app

| Issue | What happens | Suggested change | Effort |
|---|---|---|---|
| `app-2` | Resizing during an enemy turn, the pause menu or a dialog is ignored. End Turn can end up outside the window until the next resize. | Compare the window and layout sizes at the start of each frame. | S |
| `app-3` | Opening the Save screen leaves key repeat on. Holding Space then ends many turns: 10 in 0.8 s in a two-human game. | Restore the repeat setting on exit and ignore repeated Space. | S |
| `app-4` | Esc or S during the enemy turn finishes all remaining moves unseen before the menu opens. It is also the only way to skip, and nothing says so. | Pause in place, and give skipping its own visible key. | M |
| `app-5` | Fullscreen applies only during a match. In the menus the setting says ON while windowed, and the first press then saves OFF. | Use one window helper everywhere and show the real state. | M |
| `app-6` | The window changes size between menu, match and replay and never remembers yours. It has no icon. | Same helper, plus a saved window size and the existing logo as the icon. | M |
| `app-7` | There is no sound, only a greyed-out "Sound (not implemented)" row. This is roadmap item 5.4. | Six to eight short clips played from `emit_action_feedback`. Hide the row until then. | M |
| `app-8` | Live play and replays each have their own copy of the overlay and event code, so new effects don't reach replays. | Move the feedback code into one presenter that both use, in small steps. | L |

### Menus

| Issue | What happens | Suggested change | Effort |
|---|---|---|---|
| `menu-4` | Load Game ignores the name you typed, so same-day saves against the same opponent look identical. A fresh checkout shows eight such rows. | Show the name, map, turn and time. | S |
| `menu-5` | Playing again means repeating the whole setup (nine inputs in one test). Game Over has no rematch, stats or watch-replay option. | Add Play Again and Watch Replay, a small stats table, and remember the last setup. | M |
| `menu-6` | Setup doesn't explain modes, bot levels, fog, the turn limit or teams. | A one-line description of the focused option. | S |
| `menu-7` | The marker for the active language is an empty box. Korean and Chinese turn into boxes where no listed font is installed. | Draw the marker, and bundle a small CJK font or list more of them. | S |
| `menu-8` | Load, replay, graphics, unit and editor screens stay mostly English in the other four languages. | Add the missing keys and a test for untranslated text. | M |
| `menu-9` | Save confirmations and load errors go only to the terminal. | Show them in the window with the existing `show_notice` and dialog. | S |
| `menu-10` | The editor says "Saved" for new maps that New Game then leaves out because a player owns no building. | Report "Saved, but not playable yet" with the reason. | S |

![Game Over screen](images/visual_review_2026-12/game_over.png)

*There is no reason, no rematch, and the default option saves a second copy of a replay that is already saved.*

## Low-priority issues

| Issue | What happens | Effort |
|---|---|---|
| `play-17` | Damage and status text has low contrast with the ground, and repeated hits overlap. | S |
| `play-18` | Remembered enemies under fog show as letters ("B?"), and the ambush notice says "Your B stopped". | S |
| `play-19` | Each water tile is drawn as a separate pond, so seas look like stepping stones. | L |
| `play-20` | Clicking something invalid gives no reason. | S |
| `play-21` | Income and automatic paid healing change your gold with no message. | S |
| `unit-6` | Actions a unit can't use right now disappear from its menu instead of being greyed out with a reason. | S |
| `unit-7` | Balance, not UI: in isolated duels Warrior and Barbarian beat everything if they strike first, and the Warrior is the toughest unit per gold. Test in tournaments before changing any stats. | M |
| `replay-13` | The final turn number differs by one between screens, and a 2v2 win is credited to one player. | S |
| `replay-14` | Game Over saves a duplicate replay. Choosing a replay in an unsupported older format just returns to the menu. | S |
| `app-9` | Closing the pause menu freezes the game for about half a second while the sprites are rebuilt. | S |
| `menu-11` | Unit Settings carry over to every later match without a reminder. | S |
| `menu-12` | Map previews are flat colour blocks, and "Difficulty" only measures map size. | M |
| `menu-13` | The menus show almost no game art, labels sit slightly off centre, and lists ignore keypad Enter and paging keys. | M |

## Suggested order

1. **The eight small fixes** above. Done.
2. **Make a turn readable:** ranges (`play-5`), side panel (`play-12`), full health bars and ownership (`play-13`), opening zoom (`play-11`), unit rules (`unit-3`), a controls screen (`menu-3`) and the ending (`menu-2`).
3. **Show what happened:** one action listener with a pause per action (`play-4`), then the same effects in replays (`replay-1`, `replay-5`). Sound (`app-7`) can use the same hook.
4. **Make replays useful for studying agents:** window size (`replay-2`), names (`replay-4`), scrub bar (`replay-8`) and player comparison (`replay-9`).
5. **Tidy the window and menus:** `app-2` to `app-6`, then rematch (`menu-5`) and Load Game (`menu-4`).
6. **Art:** team colour on three units (`unit-2`), water (`play-19`) and menu art (`menu-13`).

## What already works well

- The forecast numbers can be trusted: 12,000 random attacks matched the engine exactly.
- The action menu offers only what the engine accepts, and moves can be taken back until the unit acts.
- Fog of war is clear, and effects never reveal hidden enemies.
- The sprites read well at 2× and 3×, and walking makes moves easy to follow.
- Drawing takes 1-5 ms of the 16.7 ms available per frame, so there is room for more UI. Scripted bots don't stall the window.
- Stepping backwards through a replay is quick, and 340 replays list in under half a second.
- Matches save their replay automatically, and crashes leave a save that loads.
- The map editor has undo, redo and clear validation messages.

## How this was checked

The real client was driven headlessly, with some checks on a virtual X11 display. Six reviewers each covered one area, and three others tried to disprove each finding by running it again. Of 85 findings, 75 were confirmed, 10 were confirmed in part and corrected, and none was refuted. Merging duplicates gave the 64 issues here. Nine of the 13 high-priority issues, and the flank label, were then reproduced once more with separate scripts. `play-4`, `play-5`, `replay-2` and `menu-3` rest on the reviewers' measurements, screenshots and a reading of the code.

**Not covered:**

- Trained-model bots, because PyTorch was not installed.
- Windows, macOS and high-DPI displays.
- Sound devices.
- The quality of the translations.
- How a full match feels to a person. Percentages about attacks come from bot games.
