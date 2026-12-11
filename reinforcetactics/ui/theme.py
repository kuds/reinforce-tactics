"""
Shared UI color theme and dimension constants for the Pygame interface.

All menu screens and the in-game renderer should import colors from here
so the visual style stays consistent across the entire game.
"""

# ── Menu chrome ──────────────────────────────────────────────────────
BG = (30, 30, 40)
TEXT = (255, 255, 255)
TEXT_SECONDARY = (200, 200, 210)
TEXT_MUTED = (160, 160, 170)
TITLE = (100, 200, 255)
SELECTED = (255, 200, 50)
HOVER = (200, 180, 100)
DISABLED = (100, 100, 120)

OPTION_BG = (50, 50, 65)
OPTION_BG_HOVER = (70, 70, 90)
OPTION_BG_SELECTED = (80, 80, 100)

PANEL_BG = (40, 40, 50)
PANEL_BORDER = (80, 80, 100)
PANEL_BUTTON_BORDER = (60, 60, 80)
BORDER = (100, 150, 200)

# Hairline border around thumbnails, map previews and list rows. Reads as a
# separator rather than a panel edge, so it is dimmer than PANEL_BORDER.
FRAME_BORDER = (100, 100, 120)
# Filler behind a preview that could not be generated.
PLACEHOLDER_BG = (50, 50, 60)
# "Nothing selected yet" / "No Preview" copy inside an empty panel.
TEXT_PLACEHOLDER = (150, 150, 150)
# Instructional copy under a title (keyboard hints, examples, prompts).
TEXT_INSTRUCTION = (180, 180, 180)
# De-emphasised inline detail, e.g. the unit-type breakdown on a save row.
TEXT_SUBTLE = (140, 140, 140)
# Neutral stand-in when a value has no player colour of its own.
TEXT_NEUTRAL = (200, 200, 200)
# Outline drawn around unit dots on a minimap preview so they stay legible
# against a same-brightness tile.
PREVIEW_UNIT_OUTLINE = (20, 20, 20)

# ── Map editor ───────────────────────────────────────────────────────
EDITOR_GRID = (60, 60, 70)
# Resting outline on an unselected palette swatch.
SWATCH_BORDER = (80, 80, 80)
# Label drawn on top of a bright swatch, where white would disappear.
SWATCH_LABEL = (0, 0, 0)
# A drawn (tied) game result.
RESULT_DRAW = (200, 200, 100)

# ── Buttons ──────────────────────────────────────────────────────────
BTN_CONFIRM = (80, 150, 80)
BTN_CONFIRM_HOVER = (100, 180, 100)
BTN_CONFIRM_BORDER_HOVER = (150, 255, 150)
BTN_CANCEL = (150, 80, 80)
BTN_CANCEL_HOVER = (180, 100, 100)
BTN_CANCEL_BORDER_HOVER = (255, 150, 150)
BTN_CLOSE = (200, 50, 50)
BTN_CLOSE_HOVER = (255, 80, 80)
BTN_QUIT = (150, 120, 50)
BTN_QUIT_HOVER = (180, 150, 70)
BTN_QUIT_BORDER_HOVER = (255, 220, 120)

# Neutral action button (API-key screen), plus its pass/fail result states.
BTN_NEUTRAL = (60, 60, 80)
BTN_TEST_OK = (50, 150, 50)
BTN_TEST_FAIL = (150, 50, 50)

BTN_END_TURN = (70, 120, 70)
BTN_END_TURN_HOVER = (100, 150, 100)
BTN_RESIGN = (120, 50, 50)
BTN_RESIGN_HOVER = (150, 70, 70)
BTN_RESIGN_BORDER = (200, 100, 100)

# Disabled-option styling (used by Menu base class for enabled=False options)
OPTION_BG_DISABLED = (45, 45, 55)
TEXT_DISABLED = DISABLED

# ── Status indicator colors ──────────────────────────────────────────
STATUS_PARALYSIS = (148, 0, 211)
STATUS_PARALYSIS_TINT = (200, 150, 255)
STATUS_HASTE = (0, 200, 255)
STATUS_ATTACK_BUFF = (255, 110, 90)
STATUS_DEFENCE_BUFF = (95, 195, 255)
STATUS_COOLDOWN = (210, 175, 100)
STATUS_DISABLED_TINT = (128, 128, 128)

STATUS_VALID = (100, 255, 100)
STATUS_INVALID = (255, 100, 100)
STATUS_WARNING = (255, 200, 100)

# ── Combat feedback & forecast colors ────────────────────────────────
COMBAT_DAMAGE_TEXT = (255, 95, 95)
COMBAT_COUNTER_TEXT = (255, 175, 85)
COMBAT_HEAL_TEXT = (100, 240, 130)
COMBAT_BUFF_TEXT = (120, 210, 255)
COMBAT_CAPTURE_TEXT = (255, 220, 90)
COMBAT_HIT_FLASH = (255, 240, 200)
FORECAST_LETHAL = (255, 85, 85)

# ── Health bars ──────────────────────────────────────────────────────
HEALTH_GOOD = (0, 200, 0)
HEALTH_INJURED = (255, 165, 0)
HEALTH_CRITICAL = (255, 0, 0)
HEALTH_BAR_BG = (100, 0, 0)
HEALTH_STRUCTURE_BG = (100, 100, 100)

HEALTH_STRUCTURE_HQ = (255, 200, 0)
HEALTH_STRUCTURE_BUILDING = (0, 200, 200)
HEALTH_STRUCTURE_TOWER = (200, 200, 200)

# ── In-game HUD ──────────────────────────────────────────────────────
# In play the HUD is a panel to the right of the board, so it never covers
# a tile or takes a click meant for one. Text sits on dark fills; the
# current player's colour is only an accent (yellow gold text on a green or
# yellow player fill measured 1.03:1 and 1.3:1).
HUD_PANEL_WIDTH = 200
HUD_PANEL_PADDING = 12
HUD_PANEL_BG = PANEL_BG
HUD_PANEL_BORDER = PANEL_BORDER
HUD_CARD_BG = (50, 50, 65)
HUD_ACCENT_WIDTH = 6
HUD_LABEL_TEXT = TEXT_MUTED
HUD_GOLD_TEXT = (255, 215, 0)
HUD_TURN_BG = (50, 50, 65)
HUD_TURN_BORDER = (100, 150, 200)
HUD_FOW_TEXT = (180, 180, 220)
HUD_FOW_BG = (40, 40, 60)
HUD_FOW_BORDER = (80, 80, 120)
TOOLTIP_BG = (30, 30, 45)

# ── Overlay colors ───────────────────────────────────────────────────
OVERLAY_MOVEMENT = (255, 255, 255)
OVERLAY_MOVEMENT_BORDER = (255, 255, 0)
OVERLAY_TARGET = (255, 100, 100)
OVERLAY_TARGET_BORDER = (255, 0, 0)
OVERLAY_ATTACK_RANGE = (255, 150, 50)
OVERLAY_ATTACK_RANGE_BORDER = (255, 100, 0)
# Unexplored terrain is unknown. Shrouded terrain remains visible from memory.
FOG_UNEXPLORED = (0, 0, 0)
OVERLAY_FOG_SHROUDED = (0, 0, 0, 110)

# Fully-faded-in alpha for each gameplay overlay
OVERLAY_MOVEMENT_ALPHA = 100
OVERLAY_TARGET_ALPHA = 120
OVERLAY_ATTACK_RANGE_ALPHA = 100

# ── Animation timing (ms) ────────────────────────────────────────────
OVERLAY_FADE_MS = 150
SELECTION_PULSE_MS = 360
STATUS_PULSE_MS = 300
UNIT_WALK_MS_PER_TILE = 100  # a moving unit's sprite crosses one tile in this time
COMBAT_FLOAT_DURATION_MS = 900
COMBAT_FLASH_DURATION_MS = 220
TURN_BANNER_DURATION_MS = 1400

# ── Dimensions ───────────────────────────────────────────────────────
BORDER_RADIUS = 8
BORDER_RADIUS_SMALL = 4
BORDER_RADIUS_DIALOG = 12
BORDER_WIDTH_HOVER = 2
BORDER_WIDTH_DIALOG = 3
HEALTH_BAR_UNIT_HEIGHT = 5
HEALTH_BAR_STRUCTURE_HEIGHT = 4
HEALTH_BAR_MARGIN = 3
MENU_OPTION_SPACING = 60
OPTION_PADDING_X = 40
OPTION_PADDING_Y = 6

# ── Menu screen layout ───────────────────────────────────────────────
# Gutter kept clear on the left/right of a centred option list, so a long
# (or translated) label is ellipsized instead of running off the window.
SCREEN_MARGIN_X = 20
# Space between the top of the window and the screen title.
TITLE_MARGIN_Y = 50
# Smallest gap left between the title and the first option row. Sized to
# clear the "Scroll Up" affordance, which is drawn just above the list.
OPTIONS_MIN_TOP_GAP = 36
# Room reserved under the option list for the scroll-down affordance and
# the "3-10 / 22" position readout.
OPTIONS_BOTTOM_RESERVE = 34
# Upper bound on simultaneously visible rows. The real count is whatever
# also fits the window, which can be lower on a small in-game screen.
MAX_VISIBLE_OPTIONS = 8

# ── Split-panel list screens (map / save / replay selection) ─────────
# Y where both panels start (below the screen title).
PANEL_TOP = 80
# Inset from the window edges, and from a panel's edge to its contents.
PANEL_MARGIN = 10

# ── Font sizes ───────────────────────────────────────────────────────
# A single type scale. Screens should pick the nearest role below rather
# than passing an ad-hoc pixel size to ``get_font``.
FONT_SIZE_TITLE = 48
FONT_SIZE_HEADING = 32
FONT_SIZE_OPTION = 32
FONT_SIZE_SUBHEADING = 28
FONT_SIZE_BODY = 24
FONT_SIZE_LABEL = 20
FONT_SIZE_HINT = 18
FONT_SIZE_CAPTION = 16
FONT_SIZE_MICRO = 14
FONT_SIZE_INDICATOR = 24

# ── Replay player controls ───────────────────────────────────────────
REPLAY_BTN_STEP = (80, 80, 120)
REPLAY_BTN_PLAY = (100, 150, 100)
REPLAY_BTN_RESTART = (150, 100, 100)
REPLAY_BTN_TURN_SKIP = (100, 100, 130)
REPLAY_BTN_SPEED = (100, 100, 150)
REPLAY_BTN_EXPORT = (70, 70, 150)
REPLAY_BTN_EXPORT_ACTIVE = (200, 50, 50)
REPLAY_BTN_EXIT = (150, 70, 70)
REPLAY_BTN_BORDER = (160, 160, 180)
REPLAY_BTN_BORDER_HOVER = (220, 220, 240)
REPLAY_PANEL_DIVIDER = (200, 200, 220)
REPLAY_PROGRESS_BG = (60, 60, 70)
REPLAY_PROGRESS_FILL = (100, 200, 100)
REPLAY_SPEED_TEXT = (200, 200, 255)

# ── Dialog overlay (modal dim) ───────────────────────────────────────
DIALOG_OVERLAY_COLOR = (0, 0, 0, 150)

# ── Frame rate (menus/dialogs unified) ───────────────────────────────
MENU_FRAMERATE = 30
