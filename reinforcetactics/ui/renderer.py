"""
Pygame rendering for the strategy game.
"""

import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import pygame

from reinforcetactics.core.mechanics import GameMechanics
from reinforcetactics.core.visibility import SHROUDED, UNEXPLORED, VISIBLE, calculate_vision_radius
from reinforcetactics.rules import (
    BUILDING_INCOME,
    CHARGE_BONUS,
    FLANK_BONUS,
    HEADQUARTERS_INCOME,
    HEAL_AMOUNT,
    MIN_MAP_SIZE,
    PARALYZE_DURATION,
    SORCERER_ATTACK_BUFF_AMOUNT,
    SORCERER_DEFENCE_BUFF_AMOUNT,
    TILE_TYPES,
    TOWER_INCOME,
    UNIT_DATA,
)
from reinforcetactics.ui import theme, widgets
from reinforcetactics.ui.assets import (
    BASE_SPRITE_COLORS,
    NEUTRAL_STRUCTURE_PALETTE,
    PLAYER_COLORS,
    STRUCTURE_TILE_TYPES,
    TEAM_PALETTES,
    TILE_IMAGES,
    TILE_SIZE,
    UNIT_ASSETS,
    tile_color,
)
from reinforcetactics.ui.sprite_animator import (
    SpriteAnimator,
    animation_key,
    desaturate_surface,
    recolor_surface,
    scale_unit_sprite,
)
from reinforcetactics.ui.widgets.text import ellipsize
from reinforcetactics.utils.clipboard import init_clipboard
from reinforcetactics.utils.fonts import get_display_font, get_font
from reinforcetactics.utils.language import get_language
from reinforcetactics.utils.settings import get_settings

# Sentinel value for Renderer.viewing_player meaning "show full board with no Fog of War"
# (distinct from None, which means "follow game_state.current_player").
FOW_OMNISCIENT = 0


def _pulse(period_ms):
    """Return a 0..1 sine pulse based on the current tick count."""
    return 0.5 + 0.5 * math.sin(pygame.time.get_ticks() / period_ms)


def _lerp_color(a, b, t):
    """Linearly interpolate between two RGB colors."""
    return tuple(int(ca + (cb - ca) * t) for ca, cb in zip(a, b))


@dataclass
class _Walk:
    """A unit's sprite walking the path of its last move, one tile per ``theme.UNIT_WALK_MS_PER_TILE``.

    Only the drawing walks: the engine has already put the unit on the
    last tile of ``path``.
    """

    unit: object
    path: list[tuple[int, int]]
    start_ms: int

    @property
    def end_ms(self):
        return self.start_ms + (len(self.path) - 1) * theme.UNIT_WALK_MS_PER_TILE

    def step_at(self, now_ms):
        """``(from_tile, to_tile, fraction)`` of the step the sprite is on at ``now_ms``; None once it has arrived."""
        if now_ms >= self.end_ms:
            return None
        index, into = divmod(max(now_ms - self.start_ms, 0), theme.UNIT_WALK_MS_PER_TILE)
        return self.path[index], self.path[index + 1], into / theme.UNIT_WALK_MS_PER_TILE


@dataclass
class _FloatingText:
    """Short-lived floating combat/status text rising above a map tile."""

    grid_x: int
    grid_y: int
    text: str
    color: tuple[int, int, int]
    start_ms: int
    duration_ms: int = theme.COMBAT_FLOAT_DURATION_MS
    offset_y: int = 0


@dataclass
class _HitFlash:
    """Brief translucent flash drawn over a tile when struck or affected."""

    grid_x: int
    grid_y: int
    color: tuple[int, int, int]
    start_ms: int
    duration_ms: int = theme.COMBAT_FLASH_DURATION_MS


def _resolve_bundled_sprites_path():
    """Locate the bundled ``assets/sprites`` directory.

    Walks up from this file (the repo ships ``assets/sprites/`` at the
    root) and also checks the current working directory. Returns ``None``
    if the directory can't be found.
    """
    from pathlib import Path

    candidates = [Path.cwd() / "assets" / "sprites"]
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "assets" / "sprites")

    for c in candidates:
        if c.is_dir():
            return str(c)
    return None


class Renderer:
    """Handles all Pygame rendering."""

    FOW_OMNISCIENT = FOW_OMNISCIENT
    MIN_ZOOM = 1
    MAX_ZOOM = 3
    DEFAULT_MAX_VIEWPORT = (960, 768)

    def __init__(
        self,
        game_state,
        replay_mode=False,
        viewing_player=None,
        headless=False,
        pixel_art=None,
        frame_board=False,
        bottom_margin=0,
        min_width=0,
        max_viewport_size=None,
        resizable=False,
    ):
        """
        Initialize the renderer.

        Args:
            game_state: GameState instance to render
            replay_mode: If True, skip rendering gameplay controls (End Turn, Resign)
            viewing_player: Player whose perspective to render (for fog of war).
                           If None, shows current player's view (or omniscient if no FOW).
                           Use ``FOW_OMNISCIENT`` (0) for omniscient spectator/replay view.
            headless: If True, render to an offscreen surface without opening a window.
                     Useful for recording videos in notebooks or CI environments.
            frame_board: Centre a small game board in the GUI play area so dialogs have room.
            bottom_margin: Extra vertical pixels reserved below the play area (e.g. for
                           ReplayPlayer's info and control bars so they never cover tiles).
            min_width: Minimum play-area width in pixels; wider play areas horizontally
                       centre the board.
            max_viewport_size: Optional ``(max_w, max_h)`` cap for the board play area so
                       large maps stay inside the screen and scroll with the camera.
                       Defaults to ``DEFAULT_MAX_VIEWPORT`` when ``frame_board=True``.
            resizable: If True (and not headless), open the display with ``pygame.RESIZABLE``.
            pixel_art: Authoritative override for pixel-art rendering.
                     ``None`` (default) uses ``settings.json``: sprites from
                     the configured paths, or the bundled ``assets/sprites/``
                     when none is set, unless ``graphics.pixel_art`` is off.
                     ``True`` always uses the bundled directory and
                     force-enables tile/unit sprites. ``False`` force-disables
                     sprite loading and uses the fallback (coloured rects +
                     unit letters), regardless of settings.
        """
        self.game_state = game_state
        self.replay_mode = replay_mode
        self.viewing_player = viewing_player  # For FOW perspective
        self.headless = headless
        self._pixel_art = pixel_art
        self._sprites_override = _resolve_bundled_sprites_path() if pixel_art is True else None
        self._bottom_margin = max(0, int(bottom_margin))
        self._frame_board = bool(frame_board)
        self._min_width = max(0, int(min_width))
        if max_viewport_size is None and self._frame_board:
            self._max_viewport_size = self.DEFAULT_MAX_VIEWPORT
        else:
            self._max_viewport_size = tuple(max_viewport_size) if max_viewport_size is not None else None
        self._resizable = bool(resizable)

        # Initialize Pygame if not already initialized
        if not pygame.get_init():
            pygame.init()

        # Camera state: integer zoom (1..MAX_ZOOM) and pixel scroll offset into the scaled board.
        self.zoom = 1
        self.camera_x = 0
        self.camera_y = 0
        self._custom_play_area_size = None
        self._zoom_tile_cache = {}
        self._zoom_sprite_cache = {}
        self._acted_sprite_cache = {}

        self.has_hud_panel = not (headless or replay_mode)
        self._compute_layout()

        # UI elements (lays out the HUD panel, which sets the window size)
        self._setup_ui_elements()

        # Setup display
        screen_width, screen_height = self.window_size
        if headless:
            # Headless: prefer a dummy SDL display so the surface lives on
            # a properly initialised SDL backbuffer. On some environments
            # (notably Google Colab) a bare ``pygame.Surface`` can leave
            # parts of the buffer uninitialised and show through as
            # garbage in captured frames. Fall back to a plain Surface if
            # the display can't be initialised, or if one already exists
            # (so we don't clobber a live game window or mutate SDL_VIDEODRIVER).
            existing = pygame.display.get_surface()
            if existing is None:
                prev_driver = os.environ.get("SDL_VIDEODRIVER")
                try:
                    if not pygame.display.get_init():
                        if prev_driver is None:
                            os.environ["SDL_VIDEODRIVER"] = "dummy"
                        pygame.display.init()
                    self.screen = pygame.display.set_mode((screen_width, screen_height))
                except pygame.error:
                    self.screen = pygame.Surface((screen_width, screen_height))
                finally:
                    if prev_driver is None:
                        os.environ.pop("SDL_VIDEODRIVER", None)
            else:
                self.screen = pygame.Surface((screen_width, screen_height))
            self.screen.fill((0, 0, 0))
        else:
            display_flags = pygame.RESIZABLE if self._resizable else 0
            if (
                self._frame_board
                and os.environ.get("SDL_VIDEODRIVER") != "dummy"
                and bool(get_settings().get("video.fullscreen", False))
            ):
                display_flags = pygame.FULLSCREEN
            self.screen = pygame.display.set_mode((screen_width, screen_height), display_flags)
            pygame.display.set_caption("Reinforce Tactics")

        # Initialize clipboard support
        if not headless:
            init_clipboard()

        # Load settings
        self.settings = get_settings()

        # Load tile images
        self.tile_images = self._load_tile_images()
        self._ocean_frame = self._make_ocean_frame()

        # Load unit images
        self.unit_images = self._load_unit_images()

        # Initialize sprite animator for animations
        self.animator = self._init_animator()

        # Animation timing
        self.last_frame_time = time.time()
        self.delta_time = 0.0

        # Units whose sprite is walking its last move (animation_key -> _Walk),
        # and each walker's step this frame (see _update_walks).
        self._walks = {}
        self._walk_steps = {}
        # The game's units at the last frame (animation_key -> unit), so the
        # animation state of one that has since left the game is dropped.
        self._known_units = {}

        # Pre-allocate tile-sized overlay surfaces used every frame.
        self._rebuild_overlay_surfaces()

        # Blend overlay cache (for unit tinting)
        self._overlay_cache = {}

        # Rendered-text caches: pygame text rendering is expensive, so HUD
        # text, tooltips, status indicators, and letter fallbacks are only
        # re-rendered when their content changes.
        self._text_cache = {}
        self._tooltip_cache = None
        self._letter_cache = {}

        # Per-overlay fade-in state: kind -> (signature, start_ticks)
        self._overlay_anim = {}

        # Transient tactical VFX & turn phase banner (no-op until triggered)
        self._floating_texts: list[_FloatingText] = []
        self._hit_flashes: list[_HitFlash] = []
        self._turn_banner: tuple[int, int, int, int] | None = None
        self._forecast_cache = None
        self._last_terrain_info_rect = pygame.Rect(0, 0, 0, 0)

    @property
    def effective_tile_size(self) -> int:
        """Rendered tile size in pixels at the active integer zoom level."""
        return TILE_SIZE * self.zoom

    def _compute_layout(self, play_area_size=None):
        """Compute ``play_area``, ``viewport_rect``, and ``board_rect`` for the active camera."""
        ts = self.effective_tile_size
        world_w = self.game_state.grid.width * ts
        world_h = self.game_state.grid.height * ts

        if play_area_size is not None:
            pa_w, pa_h = int(play_area_size[0]), int(play_area_size[1])
        else:
            pa_w, pa_h = world_w, world_h
            if self._frame_board:
                min_side = (MIN_MAP_SIZE + 4) * TILE_SIZE
                pa_w = max(min_side, pa_w)
                pa_h = max(min_side, pa_h)
            if self._max_viewport_size is not None:
                pa_w = min(pa_w, int(self._max_viewport_size[0]))
                pa_h = min(pa_h, int(self._max_viewport_size[1]))
            if self._min_width > pa_w:
                pa_w = self._min_width

        self.play_area = pygame.Rect(0, 0, pa_w, pa_h)
        self.viewport_rect = self.play_area.copy()

        if world_w <= pa_w:
            if self._frame_board and play_area_size is None and self._min_width == 0 and self.zoom == 1:
                bx = ((pa_w - world_w) // (2 * TILE_SIZE)) * TILE_SIZE
            else:
                bx = (pa_w - world_w) // 2
            bw = world_w
        else:
            bx = 0
            bw = pa_w

        if world_h <= pa_h:
            if self._frame_board and play_area_size is None and self.zoom == 1:
                by = ((pa_h - world_h) // (2 * TILE_SIZE)) * TILE_SIZE
            else:
                by = (pa_h - world_h) // 2
            bh = world_h
        else:
            by = 0
            bh = pa_h

        self.board_rect = pygame.Rect(bx, by, bw, bh)
        self._clamp_camera()

    def _clamp_camera(self):
        """Keep camera scroll offsets within the scaled board bounds."""
        ts = self.effective_tile_size
        max_cx = max(0, self.game_state.grid.width * ts - self.board_rect.width)
        max_cy = max(0, self.game_state.grid.height * ts - self.board_rect.height)
        self.camera_x = max(0, min(int(self.camera_x), max_cx))
        self.camera_y = max(0, min(int(self.camera_y), max_cy))

    def _rebuild_overlay_surfaces(self):
        """Allocate per-tile overlay surfaces at the active zoom level."""
        ts = self.effective_tile_size
        self._fog_shrouded = pygame.Surface((ts, ts), pygame.SRCALPHA)
        self._fog_shrouded.fill(theme.OVERLAY_FOG_SHROUDED)

        self._move_overlay = pygame.Surface((ts, ts))
        self._move_overlay.set_alpha(theme.OVERLAY_MOVEMENT_ALPHA)
        self._move_overlay.fill(theme.OVERLAY_MOVEMENT)

        self._target_overlay = pygame.Surface((ts, ts))
        self._target_overlay.set_alpha(theme.OVERLAY_TARGET_ALPHA)
        self._target_overlay.fill(theme.OVERLAY_TARGET)

        self._attack_range_overlay = pygame.Surface((ts, ts))
        self._attack_range_overlay.set_alpha(theme.OVERLAY_ATTACK_RANGE_ALPHA)
        self._attack_range_overlay.fill(theme.OVERLAY_ATTACK_RANGE)

    def _scaled_tile(self, surface):
        """Return ``surface`` scaled to ``effective_tile_size`` (nearest-neighbour cached)."""
        if self.zoom == 1 or surface is None:
            return surface
        key = (id(surface), self.zoom)
        cached = self._zoom_tile_cache.get(key)
        if cached is None:
            ts = self.effective_tile_size
            cached = pygame.transform.scale(surface, (ts, ts))
            self._zoom_tile_cache[key] = cached
        return cached

    def _scaled_sprite(self, surface):
        """Return a unit sprite scaled by ``self.zoom`` (nearest-neighbour cached)."""
        if self.zoom == 1 or surface is None:
            return surface
        key = (id(surface), self.zoom)
        cached = self._zoom_sprite_cache.get(key)
        if cached is None:
            w, h = surface.get_size()
            cached = scale_unit_sprite(surface, (w * self.zoom, h * self.zoom), nearest=True)
            self._zoom_sprite_cache[key] = cached
        return cached

    def pan_camera(self, dx: int, dy: int) -> tuple[int, int]:
        """Pan the board camera by ``(dx, dy)`` pixels and clamp to board bounds."""
        self.camera_x += int(dx)
        self.camera_y += int(dy)
        self._clamp_camera()
        return (self.camera_x, self.camera_y)

    def set_zoom(self, zoom: int, anchor_screen_pos: tuple[int, int] | None = None) -> int:
        """Set integer board zoom (1..MAX_ZOOM), keeping ``anchor_screen_pos`` stationary."""
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, int(zoom)))
        if new_zoom == self.zoom:
            return self.zoom

        old_ts = self.effective_tile_size
        anchor = anchor_screen_pos if anchor_screen_pos is not None else self.board_rect.center
        world_x = (anchor[0] - self.board_rect.x + self.camera_x) / old_ts
        world_y = (anchor[1] - self.board_rect.y + self.camera_y) / old_ts

        self.zoom = new_zoom
        self._zoom_tile_cache.clear()
        self._zoom_sprite_cache.clear()
        self._acted_sprite_cache.clear()
        self._rebuild_overlay_surfaces()
        self._compute_layout(play_area_size=self._custom_play_area_size or self.play_area.size)

        new_ts = self.effective_tile_size
        self.camera_x = round(world_x * new_ts - (anchor[0] - self.board_rect.x))
        self.camera_y = round(world_y * new_ts - (anchor[1] - self.board_rect.y))
        self._clamp_camera()
        return self.zoom

    def zoom_in(self, anchor_screen_pos: tuple[int, int] | None = None) -> int:
        """Increase integer zoom by 1 step."""
        return self.set_zoom(self.zoom + 1, anchor_screen_pos=anchor_screen_pos)

    def zoom_out(self, anchor_screen_pos: tuple[int, int] | None = None) -> int:
        """Decrease integer zoom by 1 step."""
        return self.set_zoom(self.zoom - 1, anchor_screen_pos=anchor_screen_pos)

    def reset_camera(self) -> None:
        """Reset camera zoom to 1x and scroll offset to origin."""
        self.camera_x = 0
        self.camera_y = 0
        if self.zoom != 1:
            self.set_zoom(1)
        else:
            self._clamp_camera()

    def center_on_tile(self, grid_x: int, grid_y: int) -> tuple[int, int]:
        """Center the viewport on logical tile ``(grid_x, grid_y)``."""
        ts = self.effective_tile_size
        target_cx = grid_x * ts + ts // 2 - self.board_rect.width // 2
        target_cy = grid_y * ts + ts // 2 - self.board_rect.height // 2
        self.camera_x = target_cx
        self.camera_y = target_cy
        self._clamp_camera()
        return (self.camera_x, self.camera_y)

    def handle_resize(self, width: int, height: int) -> None:
        """Reflow play area, camera clamping, and HUD panel after a window resize."""
        if self.headless:
            return
        hud_w = theme.HUD_PANEL_WIDTH if self.has_hud_panel else 0
        min_pa_w = max(TILE_SIZE * 4, self._min_width)
        min_pa_h = TILE_SIZE * 4
        pa_w = max(min_pa_w, int(width) - hud_w)
        pa_h = max(min_pa_h, int(height) - self._bottom_margin)
        self._custom_play_area_size = (pa_w, pa_h)
        self._compute_layout(play_area_size=self._custom_play_area_size)
        self._setup_ui_elements()
        flags = self.screen.get_flags()
        if flags & pygame.FULLSCREEN:
            # SDL has already sized the fullscreen surface. set_mode is not only
            # unneeded here: get_flags() reports FULLSCREEN as +2**31, which
            # set_mode refuses with an OverflowError.
            self.screen = pygame.display.get_surface() or self.screen
        else:
            self.screen = pygame.display.set_mode(self.window_size, flags & pygame.RESIZABLE)
        self._ocean_frame = self._make_ocean_frame()

    def is_point_on_board(self, pos: tuple[int, int]) -> bool:
        """Whether screen pixel ``pos`` lies inside the visible board viewport."""
        return bool(self.board_rect.collidepoint(pos))

    def _use_sprites(self):
        """Whether to load sprites at all (False draws coloured tiles and letters)."""
        if self._pixel_art is not None:
            return self._pixel_art
        return bool(self.settings.get("graphics.pixel_art", True))

    def _resolve_sprites_path(self, category):
        """Resolve the sprite directory for a category.

        ``pixel_art=True`` always uses the bundled ``assets/sprites/``.
        Otherwise a path from the Graphics settings wins, and the bundled
        directory is the default when none is set.
        """
        base = self._sprites_override
        if not base:
            configured = self.settings.get_sprites_path(category)
            if configured:
                return configured
            # Custom static unit sprites with no sheets configured: the
            # bundled sheets would take priority and hide them.
            if category == "animation" and self.settings.get_sprites_path("units"):
                return ""
            base = _resolve_bundled_sprites_path()
            if not base:
                return ""
        subdir = {"units": "units", "tiles": "tiles", "animation": "units"}.get(category, category)
        return os.path.join(base, subdir)

    def _load_tile_images(self):
        """Load tile images, discover variants, and generate team-coloured
        structure variants.

        Variant discovery: for each base filename (e.g. ``grass.png``)
        we also look for ``grass_2.png``, ``grass_3.png``, etc.  Each
        position on the map deterministically picks one variant so the
        terrain looks varied but stays stable across frames.
        """
        tile_images = {}  # type_name -> base surface (single)
        tile_variants = {}  # type_name -> [surface, ...]

        # Letter mode (pixel_art=False or graphics.pixel_art off)
        if not self._use_sprites():
            self.tile_variants = {}
            self.team_tile_variants = {}
            return tile_images

        use_tile_sprites = bool(self._sprites_override) or self.settings.get("graphics.use_tile_sprites", True)
        tile_sprites_path = self._resolve_sprites_path("tiles")

        for tile_type, filename in TILE_IMAGES.items():
            variants = []

            # --- base image ---
            try:
                if use_tile_sprites and tile_sprites_path:
                    full_path = os.path.join(tile_sprites_path, filename)
                else:
                    full_path = filename

                image = pygame.image.load(full_path)
                if not self.headless:
                    image = image.convert_alpha()
                base_surface = pygame.transform.scale(image, (TILE_SIZE, TILE_SIZE))
                tile_images[tile_type] = base_surface
                variants.append(base_surface)
            except (pygame.error, FileNotFoundError):
                tile_images[tile_type] = None

            # --- numbered variants (_2, _3, _4, ...) ---
            if use_tile_sprites and tile_sprites_path and variants:
                stem, ext = os.path.splitext(filename)
                num = 2
                while True:
                    variant_name = f"{stem}_{num}{ext}"
                    variant_path = os.path.join(tile_sprites_path, variant_name)
                    try:
                        img = pygame.image.load(variant_path)
                        if not self.headless:
                            img = img.convert_alpha()
                        variants.append(pygame.transform.scale(img, (TILE_SIZE, TILE_SIZE)))
                        num += 1
                    except (pygame.error, FileNotFoundError):
                        break

            if variants:
                tile_variants[tile_type] = variants

        self.tile_variants = tile_variants

        # Generate team-coloured variants for structure tiles
        self.team_tile_variants = {}
        self._generate_team_tile_variants(tile_variants)

        return tile_images

    def _generate_team_tile_variants(self, tile_variants):
        """
        Create team-coloured copies of structure tile sprite variants.

        For every visual variant of each structure type, replaces the
        base blue palette with each team's colours and a neutral gray
        palette for unowned structures.  Results are stored in
        ``self.team_tile_variants[(tile_type_name, player)]`` as lists
        matching the base variant order.
        """
        if not BASE_SPRITE_COLORS:
            return

        for tile_type_name in STRUCTURE_TILE_TYPES:
            base_list = tile_variants.get(tile_type_name)
            if not base_list:
                continue

            # Neutral variants (player=None)
            self.team_tile_variants[(tile_type_name, None)] = [
                self._recolor_tile(s, BASE_SPRITE_COLORS, NEUTRAL_STRUCTURE_PALETTE) for s in base_list
            ]

            # Per-team variants
            for player, palette in TEAM_PALETTES.items():
                if palette is None:
                    self.team_tile_variants[(tile_type_name, player)] = base_list
                else:
                    self.team_tile_variants[(tile_type_name, player)] = [
                        self._recolor_tile(s, BASE_SPRITE_COLORS, palette) for s in base_list
                    ]

    @staticmethod
    def _recolor_tile(surface, base_colors, team_colors):
        """Replace base palette colours with team colours in a tile surface."""
        return recolor_surface(surface, base_colors, team_colors)

    def _load_unit_images(self):
        """Load unit images from configured sprites path."""
        unit_images = {}

        # Letter mode (pixel_art=False or graphics.pixel_art off)
        if not self._use_sprites():
            return unit_images

        # Get the configured unit sprites path
        unit_sprites_path = self._resolve_sprites_path("units")
        if not unit_sprites_path:
            return unit_images

        # Load sprite for each unit type
        for unit_type, unit_assets in UNIT_ASSETS.items():
            static_path = unit_assets.get("static_path", "")
            if static_path:
                try:
                    full_path = os.path.join(unit_sprites_path, static_path)
                    image = pygame.image.load(full_path)
                    if not self.headless:
                        image = image.convert_alpha()
                    unit_images[unit_type] = scale_unit_sprite(image, TILE_SIZE)
                except (pygame.error, FileNotFoundError):
                    unit_images[unit_type] = None

        return unit_images

    def _init_animator(self):
        """Initialize the sprite animator for unit animations."""
        # Letter mode (pixel_art=False or graphics.pixel_art off)
        if not self._use_sprites():
            return None

        animation_path = self._resolve_sprites_path("animation")
        if not animation_path:
            return None

        return SpriteAnimator(animation_path, headless=self.headless)

    def _make_ocean_frame(self):
        """Cache decorative ocean around the board without adding tiles to the game."""
        if not self._frame_board and self.board_rect == self.play_area:
            return None
        frame = pygame.Surface(self.play_area.size)
        frame.fill(tile_color("o", None))
        sprite = self.tile_images.get("OCEAN")
        if sprite:
            for y in range(0, frame.get_height(), TILE_SIZE):
                for x in range(0, frame.get_width(), TILE_SIZE):
                    frame.blit(sprite, (x, y))
        return frame

    def reload_sprites(self):
        """Reload sprites after settings change."""
        self._zoom_tile_cache.clear()
        self._zoom_sprite_cache.clear()
        self._acted_sprite_cache.clear()
        self.tile_images = self._load_tile_images()
        self._ocean_frame = self._make_ocean_frame()
        self.unit_images = self._load_unit_images()
        self.animator = self._init_animator()

    def _setup_ui_elements(self):
        """Lay out the HUD and pre-render its static labels (localized).

        In play the HUD is a panel to the right of the board: the player
        card, gold and turn at the top, End Turn and Resign at the bottom.
        Without the panel (replays, headless capture) there are no buttons.
        """
        lang = get_language()

        self._hud_font = get_font(theme.FONT_SIZE_SUBHEADING)
        self._hud_caption_font = get_font(theme.FONT_SIZE_HINT)
        self._hud_title_font = get_display_font(theme.FONT_SIZE_BODY)
        self._hud_button_font = get_display_font(theme.FONT_SIZE_BODY)
        self._hud_badge_font = get_font(theme.FONT_SIZE_LABEL)

        self._hud_player_label = lang.get("player", "Player")
        self._hud_gold_label = lang.get("gold", "Gold")
        self._hud_turn_label = lang.get("turn", "Turn")

        pad = theme.HUD_PANEL_PADDING
        content_width = theme.HUD_PANEL_WIDTH - 2 * pad
        text_width = content_width - 16

        def label(font, text, color):
            return font.render(ellipsize(text, font, text_width), True, color)

        self._end_turn_text = lang.get("end_turn", "End Turn")
        self._resign_text = lang.get("resign", "Resign")
        self._end_turn_label = label(self._hud_button_font, self._end_turn_text, theme.TEXT)
        self._resign_label = label(self._hud_button_font, self._resign_text, theme.TEXT)
        self._fow_label = label(self._hud_badge_font, lang.get("player_config.fog_of_war", "Fog of War"), theme.HUD_FOW_TEXT)
        self._hud_gold_caption = label(self._hud_caption_font, self._hud_gold_label, theme.HUD_LABEL_TEXT)
        self._hud_turn_caption = label(self._hud_caption_font, self._hud_turn_label, theme.HUD_LABEL_TEXT)

        if not self.has_hud_panel:
            self.hud_rect = pygame.Rect(self.play_area.right, 0, 0, self.play_area.height)
            self.end_turn_button = pygame.Rect(0, 0, 0, 0)
            self.resign_button = pygame.Rect(0, 0, 0, 0)
            self._end_turn_widget = None
            self._resign_widget = None
            return

        x = self.play_area.right + pad
        stat_height = self._hud_caption_font.get_height() + self._hud_font.get_height()
        self._hud_player_card = pygame.Rect(x, pad, content_width, 40)
        self._hud_gold_pos = (x, self._hud_player_card.bottom + 16)
        self._hud_turn_pos = (x, self._hud_gold_pos[1] + stat_height + 12)
        self._hud_fow_pos = (x, self._hud_turn_pos[1] + stat_height + 16)
        info_bottom = self._hud_fow_pos[1] + self._fow_label.get_height() + 4

        # End Turn and Resign sit at the bottom of the panel. A board too
        # short to fit the panel beside it gets a taller window instead.
        button_height, gap = 40, 10
        height = max(self.play_area.height, info_bottom + 16 + 2 * button_height + gap + pad)
        self.hud_rect = pygame.Rect(self.play_area.right, 0, theme.HUD_PANEL_WIDTH, height)
        self.resign_button = pygame.Rect(x, height - pad - button_height, content_width, button_height)
        self.end_turn_button = pygame.Rect(x, self.resign_button.y - gap - button_height, content_width, button_height)

        end_turn_style = widgets.ButtonStyle(
            bg=theme.BTN_END_TURN,
            bg_hover=theme.BTN_END_TURN_HOVER,
            border_color=theme.TEXT,
            border_hover_color=theme.TEXT,
            border_width=2,
            border_hover_width=2,
        )
        resign_style = widgets.ButtonStyle(
            bg=theme.BTN_RESIGN,
            bg_hover=theme.BTN_RESIGN_HOVER,
            border_color=theme.BTN_RESIGN_BORDER,
            border_hover_color=theme.BTN_RESIGN_BORDER,
            border_width=2,
            border_hover_width=2,
        )
        self._end_turn_widget = widgets.Button(
            self.end_turn_button, self._end_turn_text, self._hud_button_font, style=end_turn_style, text_padding=8
        )
        self._resign_widget = widgets.Button(
            self.resign_button, self._resign_text, self._hud_button_font, style=resign_style, text_padding=8
        )

    @property
    def window_size(self):
        """(width, height) of the window: the board, plus the HUD panel and optional bottom margin."""
        return self.hud_rect.right, max(self.play_area.height, self.hud_rect.height) + self._bottom_margin

    def get_unit_icon(self, unit_type: str, player: int, size: int = 22) -> pygame.Surface | None:
        """Return a scaled team-colored idle sprite icon for ``unit_type``, or None in letter mode."""
        frame = None
        animator = getattr(self, "animator", None)
        if animator is not None and animator.has_animations(unit_type):
            unit_frames = animator.team_sheets.get((unit_type, player)) or animator.sprite_sheets.get(unit_type)
            if unit_frames:
                idle_frames = unit_frames.get("idle") or next(iter(unit_frames.values()), None)
                if idle_frames:
                    frame = idle_frames[0]
        if frame is None:
            unit_images = getattr(self, "unit_images", None) or {}
            frame = unit_images.get(unit_type)
        if frame is None:
            return None
        return scale_unit_sprite(frame, size, nearest=True)

    def tile_rect(self, x, y):
        """Pixel rectangle of a logical map tile in this window."""
        ts = self.effective_tile_size
        return pygame.Rect(
            self.board_rect.x + x * ts - self.camera_x,
            self.board_rect.y + y * ts - self.camera_y,
            ts,
            ts,
        )

    def grid_to_screen(self, x, y):
        """Top-left screen pixel of logical map tile ``(x, y)``."""
        return self.tile_rect(x, y).topleft

    def screen_to_grid(self, pos):
        """Map coordinates at a pixel (outside the map when the pointer is in the frame)."""
        ts = self.effective_tile_size
        return (
            (pos[0] - self.board_rect.x + self.camera_x) // ts,
            (pos[1] - self.board_rect.y + self.camera_y) // ts,
        )

    def render(self):
        """Render the entire game state."""
        # Update animation timing
        current_time = time.time()
        self.delta_time = current_time - self.last_frame_time
        self.last_frame_time = current_time

        self.screen.fill((0, 0, 0))
        if self._ocean_frame is not None:
            self.screen.blit(self._ocean_frame, (0, 0))

        self._forget_removed_units()
        self._update_walks()

        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self.play_area)
        try:
            # Draw grid
            self._draw_grid()

            # Draw units
            self._draw_units()

            # Draw hit flashes and floating combat numbers when active
            if self._hit_flashes or self._floating_texts:
                self._draw_combat_effects()
        finally:
            self.screen.set_clip(prev_clip)

        # Draw UI
        self._draw_ui()

        # Draw transient turn phase banner across play area when active
        if self._turn_banner is not None:
            self._draw_turn_banner()

        # Note: pygame.display.flip() is called by the main game loop

    def _draw_grid(self):
        """Draw visible tiles in the grid (culled to the camera viewport)."""
        # Determine which player's perspective to use for fog of war
        fow_player = self._get_fow_player()
        ts = self.effective_tile_size
        if self.board_rect.width <= 0 or self.board_rect.height <= 0:
            return

        min_x = max(0, self.camera_x // ts)
        max_x = min(self.game_state.grid.width, (self.camera_x + self.board_rect.width + ts - 1) // ts + 1)
        min_y = max(0, self.camera_y // ts)
        max_y = min(self.game_state.grid.height, (self.camera_y + self.board_rect.height + ts - 1) // ts + 1)

        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                tile = self.game_state.grid.tiles[y][x]
                self._draw_tile(tile, fow_player)

    def _get_fow_player(self):
        """Get the player whose fog of war perspective to render.

        Returns ``None`` when Fog of War is disabled or omniscient view
        (``viewing_player == FOW_OMNISCIENT``) is active.
        """
        if not self.game_state.fog_of_war:
            return None  # No FOW, show everything

        if self.viewing_player == FOW_OMNISCIENT:
            return None  # Omniscient spectator/replay view

        if self.viewing_player is not None:
            return self.viewing_player

        # Default to current player
        return self.game_state.current_player

    def _is_ally_or_self(self, unit_player, fow_player):
        """Whether ``unit_player`` is ``fow_player`` or on the same team."""
        if unit_player == fow_player:
            return True
        are_allies = getattr(self.game_state, "are_allies", None)
        return bool(are_allies and are_allies(unit_player, fow_player))

    def get_fow_perspective_label(self):
        """Short human-readable label for the active Fog of War perspective."""
        if not self.game_state.fog_of_war:
            return ""
        if self.viewing_player == FOW_OMNISCIENT:
            return "All"
        return f"P{self._get_fow_player()}"

    def _get_visibility_state(self, x, y, player):
        """Get the visibility state of a tile for a player."""
        if player is None or not self.game_state.fog_of_war:
            return VISIBLE

        vis_map = self.game_state.visibility_maps.get(player)
        if vis_map is None:
            return VISIBLE

        return vis_map.get_visibility_state(x, y)

    def _draw_tile(self, tile, fow_player=None):
        """Draw a single tile with improved visuals and fog of war."""
        rect = self.tile_rect(tile.x, tile.y)

        # Check visibility state for fog of war
        vis_state = self._get_visibility_state(tile.x, tile.y, fow_player)
        if vis_state == UNEXPLORED:
            self.screen.fill(theme.FOG_UNEXPLORED, rect)
            return

        tile_type_name = TILE_TYPES.get(tile.type, "OCEAN")

        # Under fog of war a structure is drawn with the owner the viewer
        # knows (GameState.known_structure: live in sight, else as last
        # seen, HQs known from the start), never the live one: sprite
        # variants and the fallback colour are both owner-coloured and show
        # through the fog overlay (review pygame-12).
        shown_owner = self._shown_structure_owner(tile, fow_player) if tile.is_capturable() else tile.player

        # For structures, pick from team-coloured variants; for terrain,
        # pick from tile variants.  Selection is deterministic per
        # position so each tile always shows the same variant.
        variants = None
        if tile_type_name in STRUCTURE_TILE_TYPES:
            variants = self.team_tile_variants.get((tile_type_name, shown_owner))
        if variants is None:
            variants = self.tile_variants.get(tile_type_name)

        tile_surface = None
        if variants:
            idx = (tile.x * 7 + tile.y * 13) % len(variants)
            tile_surface = variants[idx]
        if tile_surface is None:
            tile_surface = self.tile_images.get(tile_type_name)

        if tile_surface:
            self.screen.blit(self._scaled_tile(tile_surface), rect)
        else:
            color = tile_color(tile.type, shown_owner)
            pygame.draw.rect(self.screen, color, rect)

            # Add visual variety to tiles
            if tile.type == "p":  # Grass - checkerboard pattern
                if (tile.x + tile.y) % 2 == 0:
                    lighter = tuple(min(c + 15, 255) for c in color)
                    pygame.draw.rect(self.screen, lighter, rect)

            elif tile.type == "o":  # Ocean - checkerboard pattern
                if (tile.x + tile.y) % 2 == 0:
                    lighter = tuple(min(c + 15, 255) for c in color)
                    pygame.draw.rect(self.screen, lighter, rect)

            elif tile.type == "w":  # Water - darker edges
                darker = tuple(max(c - 30, 0) for c in color)
                pygame.draw.line(self.screen, darker, rect.topleft, rect.topright, 2)
                pygame.draw.line(self.screen, darker, rect.topleft, rect.bottomleft, 2)

            elif tile.type == "m":  # Mountain - lighter top
                lighter = tuple(min(c + 40, 255) for c in color)
                top_rect = pygame.Rect(rect.x, rect.y, rect.width, rect.height // 2)
                pygame.draw.rect(self.screen, lighter, top_rect)

            elif tile.type == "f":  # Forest - random dots for texture
                # Local RNG: reseeding the global random module here would
                # make gameplay rolls (e.g. Rogue evade) deterministic after
                # every rendered frame.
                rng = random.Random(tile.x * 1000 + tile.y)
                for _ in range(3):
                    x = rect.x + rng.randint(5, rect.width - 5)
                    y = rect.y + rng.randint(5, rect.height - 5)
                    darker = tuple(max(c - 20, 0) for c in color)
                    pygame.draw.circle(self.screen, darker, (x, y), 2)

            elif tile.type == "r":  # Road - center stripe
                stripe_color = tuple(min(c + 30, 255) for c in color)
                center_y = rect.centery
                pygame.draw.line(self.screen, stripe_color, (rect.left, center_y), (rect.right, center_y), 2)

            elif tile.type in ["h", "b", "t"]:  # Structures - border highlight
                # Border in the known owner's colour (every HQ is known from
                # the start; other structures once seen)
                if shown_owner:
                    player_color = PLAYER_COLORS.get(shown_owner, (255, 255, 255))
                    pygame.draw.rect(self.screen, player_color, rect, 3)

            # Tile border
            pygame.draw.rect(self.screen, (0, 0, 0), rect, 1)

        # Draw structure health bar (only for capturable structures and visible tiles)
        if tile.is_capturable() and tile.health is not None:
            if vis_state == VISIBLE:
                self._draw_structure_health_bar(tile)

        if vis_state == SHROUDED:
            self.screen.blit(self._fog_shrouded, rect)

    def _shown_structure_owner(self, tile, fow_player):
        """The owner of structure ``tile`` as ``fow_player`` knows it (live without fog)."""
        if fow_player is None:
            return tile.player
        known = self.game_state.known_structure(fow_player, tile.x, tile.y)
        return known.owner if known is not None else None

    def _draw_structure_health_bar(self, tile):
        """Draw health bar for structures."""
        ts = self.effective_tile_size
        margin = theme.HEALTH_BAR_MARGIN
        bar_width = ts - 2 * margin
        bar_height = theme.HEALTH_BAR_STRUCTURE_HEIGHT
        rect = self.tile_rect(tile.x, tile.y)
        bar_x, bar_y = rect.x + margin, rect.y + margin

        # Background
        pygame.draw.rect(self.screen, theme.HEALTH_STRUCTURE_BG, (bar_x, bar_y, bar_width, bar_height))

        # Foreground
        health_percentage = tile.health / tile.max_health
        current_bar_width = int(bar_width * health_percentage)

        if tile.type == "h":
            health_color = theme.HEALTH_STRUCTURE_HQ
        elif tile.type == "b":
            health_color = theme.HEALTH_STRUCTURE_BUILDING
        else:
            health_color = theme.HEALTH_STRUCTURE_TOWER

        pygame.draw.rect(self.screen, health_color, (bar_x, bar_y, current_bar_width, bar_height))
        pygame.draw.rect(self.screen, (0, 0, 0), (bar_x, bar_y, bar_width, bar_height), 1)

    def _draw_units(self):
        """Draw all units.

        Sprites are taller than a tile and overflow it upward, so standing
        units are drawn top to bottom (by ``y``, then ``x``): a unit lower on
        the screen stands in front of the one above it. Walking units go on
        after them, so they pass over the units they walk through. Health
        bars and status badges go on in a last pass so no neighbour's sprite
        covers them.
        """
        fow_player = self._get_fow_player()

        standing = []
        walking = []
        for unit in self.game_state.units:
            # With fog of war, only draw visible units (own + allied units + units in visible tiles)
            if (
                fow_player is not None
                and not self._is_ally_or_self(unit.player, fow_player)
                and not self._unit_in_sight(unit, fow_player)
            ):
                continue
            if animation_key(unit) in self._walk_steps:
                walking.append(unit)
            else:
                standing.append(unit)

        standing.sort(key=lambda u: (u.y, u.x))
        walking.sort(key=lambda u: self._unit_origin(u)[::-1])
        shown = standing + walking

        if fow_player is not None:
            live_positions = {(u.x, u.y) for u in shown}
            self._draw_last_seen_ghosts(fow_player, live_positions)

        for unit in shown:
            self._draw_unit(unit)
        for unit in shown:
            self._draw_unit_status(unit)

    def _draw_last_seen_ghosts(self, fow_player, live_positions):
        """Draw faded ghost indicators for remembered enemy units on shrouded tiles."""
        vis_map = self.game_state.visibility_maps.get(fow_player)
        if vis_map is None or not vis_map.last_seen_units:
            return

        ts = self.effective_tile_size
        ghost_font = get_font(18)
        for (gx, gy), snap in vis_map.last_seen_units.items():
            if (gx, gy) in live_positions or self._is_ally_or_self(snap.owner, fow_player):
                continue
            if vis_map.get_visibility_state(gx, gy) != SHROUDED:
                continue

            rect = self.tile_rect(gx, gy)
            if not rect.colliderect(self.play_area):
                continue
            ghost = pygame.Surface((ts, ts), pygame.SRCALPHA)
            player_color = PLAYER_COLORS.get(snap.owner, (200, 200, 200))
            inner = pygame.Rect(4, 4, ts - 8, ts - 8)
            pygame.draw.rect(ghost, (*player_color[:3], 65), inner, border_radius=4)
            pygame.draw.rect(ghost, (*player_color[:3], 150), inner, 1, border_radius=4)

            label = ghost_font.render(f"{snap.unit_type}?", True, (220, 220, 220))
            label.set_alpha(180)
            ghost.blit(label, label.get_rect(center=(ts // 2, ts // 2)))
            self.screen.blit(ghost, rect.topleft)

    def _unit_in_sight(self, unit, player):
        """Whether ``player`` sees ``unit``: its tile is VISIBLE to them.

        While the unit walks, both ends of the step it is on must be, so an
        enemy leaving the fog appears only once it has stepped out, and one
        walking into it vanishes as it steps off the last tile in sight:
        its path through the fog is never drawn.
        """
        step = self._walk_steps.get(animation_key(unit))
        tiles = step[:2] if step else [(unit.x, unit.y)]
        return all(self._get_visibility_state(x, y, player) == VISIBLE for x, y in tiles)

    def _unit_origin(self, unit):
        """Top-left pixel ``unit`` is drawn at: its tile, or part way along the step it is walking."""
        step = self._walk_steps.get(animation_key(unit))
        if step is None:
            return self.tile_rect(unit.x, unit.y).topleft
        (x0, y0), (x1, y1), t = step
        ts = self.effective_tile_size
        return (
            self.board_rect.x + round((x0 + (x1 - x0) * t) * ts) - self.camera_x,
            self.board_rect.y + round((y0 + (y1 - y0) * t) * ts) - self.camera_y,
        )

    def _draw_unit(self, unit):
        """
        Draw a single unit's body (status overlays are :meth:`_draw_unit_status`).

        Rendering priority (cascading fallback):
        1. Animated sprite sheet (if available and not disabled)
        2. Static sprite image (if available and not disabled)
        3. Letter representation (always available as fallback)
        """
        # Check settings for what's disabled
        animations_disabled = self.settings.get("graphics.disable_animations", False)
        static_sprites_disabled = self.settings.get("graphics.disable_unit_sprites", False)

        # Try animated sprite first (if not disabled)
        if not animations_disabled:
            if self.animator and self.animator.has_animations(unit.type):
                animated_frame = self.animator.get_frame(unit, self.delta_time)
                if animated_frame:
                    self._draw_unit_sprite(unit, animated_frame)
                    return

        # Fall back to static sprite (if not disabled)
        if not static_sprites_disabled:
            static_sprite = self.unit_images.get(unit.type)
            if static_sprite:
                self._draw_unit_sprite(unit, static_sprite)
                return

        # Fall back to letter representation
        self._draw_unit_letter(unit)

    def _draw_unit_status(self, unit):
        """Draw a unit's status badges and health bar, anchored to its tile (or its step while walking)."""
        self._draw_paralysis_indicator(unit)
        self._draw_haste_indicator(unit)
        self._draw_buff_indicators(unit)
        self._draw_cooldown_indicator(unit)
        self._draw_unit_health_bar(unit)

    def _get_status_badge_surface(self, cache_key, text, color):
        """Build and cache a tight pill surface for a unit status badge at the current zoom."""
        zoom = self.zoom
        full_key = ("status_badge", cache_key, zoom)
        cached = self._text_cache.get(full_key)
        if cached is not None and cached[0] == (text, color):
            return cached[1]

        font_size = 9 if zoom <= 1 else 10 + 4 * (zoom - 1)
        pad_x = 1 if zoom <= 1 else 2 + zoom
        pad_y = 1 if zoom <= 1 else 2
        radius = 2 if zoom <= 1 else theme.BORDER_RADIUS_SMALL

        raw = get_font(font_size).render(text, True, color)
        bbox = raw.get_bounding_rect()
        glyph = raw.subsurface(bbox).copy() if bbox.width > 0 and bbox.height > 0 else raw

        pill_w = glyph.get_width() + 2 * pad_x + 2
        pill_h = glyph.get_height() + 2 * pad_y + 2
        pill = pygame.Surface((pill_w, pill_h), pygame.SRCALPHA)
        pill_rect = pill.get_rect()
        pygame.draw.rect(pill, (*theme.TOOLTIP_BG, 235), pill_rect, border_radius=radius)
        pygame.draw.rect(pill, color, pill_rect, 1, border_radius=radius)
        pill.blit(glyph, glyph.get_rect(center=pill_rect.center))

        self._text_cache[full_key] = ((text, color), pill)
        return pill

    def _draw_status_badge(self, cache_key, text, color, *, topright=None, bottomleft=None, topleft=None, bottomright=None):
        """Draw a compact status badge: dark pill, colored border and text.

        Sized to stay inside a single tile corner so simultaneous badges
        (buff, paralysis, haste, cooldown) never overlap each other or hide
        the unit sprite.
        """
        pill = self._get_status_badge_surface(cache_key, text, color)
        if topright is not None:
            rect = pill.get_rect(topright=topright)
        elif topleft is not None:
            rect = pill.get_rect(topleft=topleft)
        elif bottomright is not None:
            rect = pill.get_rect(bottomright=bottomright)
        else:
            rect = pill.get_rect(bottomleft=bottomleft)
        self.screen.blit(pill, rect)
        return rect

    def _draw_paralysis_indicator(self, unit):
        """Draw paralysis indicator if unit is paralyzed (pulsing border)."""
        if not unit.is_paralyzed():
            return

        ts = self.effective_tile_size
        inset = 1 if self.zoom <= 1 else 3
        tile_rect = pygame.Rect(*self._unit_origin(unit), ts, ts)
        border_color = _lerp_color(theme.STATUS_PARALYSIS, theme.STATUS_PARALYSIS_TINT, _pulse(theme.STATUS_PULSE_MS))
        pygame.draw.rect(self.screen, border_color, tile_rect, 3)

        return self._draw_status_badge(
            f"paralysis_{unit.paralyzed_turns}",
            f"P{unit.paralyzed_turns}",
            theme.STATUS_PARALYSIS_TINT,
            topright=(tile_rect.right - inset, tile_rect.top + inset),
        )

    def _draw_haste_indicator(self, unit):
        """Draw haste indicator if unit is hasted."""
        if not unit.is_hasted:
            return None

        # Anchored just above the health bar so neither covers the other.
        ts = self.effective_tile_size
        inset = 1 if self.zoom <= 1 else 3
        left, top = self._unit_origin(unit)
        bar_top = top + ts - theme.HEALTH_BAR_UNIT_HEIGHT - theme.HEALTH_BAR_MARGIN
        return self._draw_status_badge(
            "haste",
            "H",
            theme.STATUS_HASTE,
            bottomleft=(left + inset, bar_top - 1),
        )

    def _draw_buff_indicators(self, unit):
        """Draw compact ATK+/DEF+ buff badge in the top-left corner of the tile."""
        atk_turns = getattr(unit, "attack_buff_turns", 0)
        def_turns = getattr(unit, "defence_buff_turns", 0)
        if atk_turns <= 0 and def_turns <= 0:
            return None
        inset = 1 if self.zoom <= 1 else 3
        left, top = self._unit_origin(unit)
        if atk_turns > 0 and def_turns > 0:
            return self._draw_status_badge("buff_ad", "AD", theme.SELECTED, topleft=(left + inset, top + inset))
        if atk_turns > 0:
            return self._draw_status_badge("buff_atk", "A+", theme.STATUS_ATTACK_BUFF, topleft=(left + inset, top + inset))
        return self._draw_status_badge("buff_def", "D+", theme.STATUS_DEFENCE_BUFF, topleft=(left + inset, top + inset))

    def _draw_cooldown_indicator(self, unit):
        """Draw compact cooldown badge in the bottom-right above the HP bar when an ability is cooling down."""
        max_cd = max(
            int(getattr(unit, "paralyze_cooldown", 0) or 0),
            int(getattr(unit, "haste_cooldown", 0) or 0),
            int(getattr(unit, "attack_buff_cooldown", 0) or 0),
            int(getattr(unit, "defence_buff_cooldown", 0) or 0),
        )
        if max_cd <= 0:
            return None
        ts = self.effective_tile_size
        inset = 1 if self.zoom <= 1 else 3
        left, top = self._unit_origin(unit)
        bar_top = top + ts - theme.HEALTH_BAR_UNIT_HEIGHT - theme.HEALTH_BAR_MARGIN
        return self._draw_status_badge(
            f"cooldown_{max_cd}",
            f"{max_cd}t",
            theme.STATUS_COOLDOWN,
            bottomright=(left + ts - inset, bar_top - 1),
        )

    def _get_acted_sprite(self, sprite):
        """Return a cached desaturated copy of ``sprite`` for acted/exhausted units."""
        key = (id(sprite), self.zoom)
        cached = self._acted_sprite_cache.get(key)
        if cached is None:
            cached = desaturate_surface(sprite)
            self._acted_sprite_cache[key] = cached
        return cached

    def _is_done_for_the_turn(self, unit) -> bool:
        """Whether to grey ``unit`` out as having nothing left to do this turn.

        Only the player to move has such units. ``can_move`` and
        ``can_attack`` are set when a player's turn starts, so for everyone
        else they still hold what was left at the end of their last turn:
        testing the flags alone greyed the whole enemy army on your turn.
        Once the game is over nobody is to move: a turn-limit draw stops just
        before the first player's flags are set again.
        """
        game = self.game_state
        return unit.player == game.current_player and not (game.game_over or unit.can_move or unit.can_attack)

    def _draw_unit_sprite(self, unit, sprite):
        """Draw a unit using its sprite image."""
        scaled_sprite = self._scaled_sprite(sprite)
        is_exhausted = self._is_done_for_the_turn(unit)
        is_paralyzed = unit.is_paralyzed()

        if is_exhausted:
            display_sprite = self._get_acted_sprite(scaled_sprite)
            if is_paralyzed:
                display_sprite = display_sprite.copy()
                display_sprite.blit(
                    self._get_overlay(scaled_sprite.get_size(), theme.STATUS_PARALYSIS_TINT),
                    (0, 0),
                    special_flags=pygame.BLEND_MULT,
                )
        elif is_paralyzed:
            display_sprite = scaled_sprite.copy()
            display_sprite.blit(
                self._get_overlay(scaled_sprite.get_size(), theme.STATUS_PARALYSIS_TINT),
                (0, 0),
                special_flags=pygame.BLEND_MULT,
            )
        else:
            display_sprite = scaled_sprite

        # Subtle team-colored base bar under the feet (replaces the old 2px full-tile neon box
        # now that unit palettes recolor Rogue/Sorcerer/Archer/Knight/Mage/Warrior/Cleric cleanly).
        ts = self.effective_tile_size
        left, top = self._unit_origin(unit)
        player_color = PLAYER_COLORS.get(unit.player, (255, 255, 255))
        base_bar = pygame.Rect(left + 4, top + ts - 2, max(4, ts - 8), 2)
        pygame.draw.rect(self.screen, player_color, base_bar)

        # Stand the sprite on the tile: its bottom edge (the feet line) on the
        # tile's bottom edge, centred horizontally. A sprite larger than the
        # tile overflows it upward and sideways.
        sprite_rect = display_sprite.get_rect(midbottom=(left + ts // 2, top + ts))
        self.screen.blit(display_sprite, sprite_rect)

    def _get_overlay(self, size, color):
        """Return a cached solid-colour overlay surface for blend effects."""
        key = (size, color)
        surface = self._overlay_cache.get(key)
        if surface is None:
            surface = pygame.Surface(size)
            surface.fill(color)
            self._overlay_cache[key] = surface
        return surface

    def _draw_unit_letter(self, unit):
        """Draw a unit using its letter representation (fallback)."""
        color = UNIT_ASSETS[unit.type]["color"]

        # Gray out if can't act
        if self._is_done_for_the_turn(unit):
            color = tuple(c // 2 for c in color)

        # Purple tint for paralyzed
        if unit.is_paralyzed():
            color = tuple(min(int(c * 0.6 + 128 * 0.4), 255) for c in color)

        # Letter + outline surfaces are cached per (type, color, zoom); rendering
        # them fresh every frame for every unit is expensive.
        ts = self.effective_tile_size
        key = (unit.type, color, self.zoom)
        cached = self._letter_cache.get(key)
        if cached is None:
            font = get_font(28 * self.zoom)
            cached = (font.render(unit.type, True, color), font.render(unit.type, True, (0, 0, 0)))
            self._letter_cache[key] = cached
        text, outline_text = cached

        left, top = self._unit_origin(unit)
        text_rect = text.get_rect(center=(left + ts // 2, top + ts // 2))

        # Black outline
        for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)]:
            outline_rect = text_rect.copy()
            outline_rect.x += dx
            outline_rect.y += dy
            self.screen.blit(outline_text, outline_rect)

        self.screen.blit(text, text_rect)

    def _draw_unit_health_bar(self, unit):
        """Draw health bar for a unit."""
        ts = self.effective_tile_size
        margin = theme.HEALTH_BAR_MARGIN
        bar_width = ts - 2 * margin
        bar_height = theme.HEALTH_BAR_UNIT_HEIGHT
        left, top = self._unit_origin(unit)
        bar_x = left + margin
        bar_y = top + ts - bar_height - margin

        # Background
        pygame.draw.rect(self.screen, theme.HEALTH_BAR_BG, (bar_x, bar_y, bar_width, bar_height))

        # Foreground
        health_percentage = unit.health / unit.max_health
        current_bar_width = int(bar_width * health_percentage)

        if health_percentage > 0.5:
            health_color = theme.HEALTH_GOOD
        elif health_percentage > 0.25:
            health_color = theme.HEALTH_INJURED
        else:
            health_color = theme.HEALTH_CRITICAL

        pygame.draw.rect(self.screen, health_color, (bar_x, bar_y, current_bar_width, bar_height))
        pygame.draw.rect(self.screen, (0, 0, 0), (bar_x, bar_y, bar_width, bar_height), 1)

    def _cached_text(self, key, text, font, color):
        """Render text through a cache, re-rendering only when it changes."""
        cached = self._text_cache.get(key)
        if cached is not None and cached[0] == (text, color):
            return cached[1]
        surface = font.render(text, True, color)
        self._text_cache[key] = ((text, color), surface)
        return surface

    def _gold_text(self):
        """The current player's balance, if the viewer can see it."""
        player = self.game_state.current_player
        viewer = self._get_fow_player()
        if viewer is not None and viewer != player:
            return "?"
        return f"{self.game_state.player_gold[player]}g"

    def _turn_text(self):
        """The turn number, out of the turn limit when there is one."""
        text = str(self.game_state.turn_number + 1)
        if self.game_state.max_turns:
            text += f" / {self.game_state.max_turns}"
        return text

    def _draw_ui(self):
        """Draw the HUD: the side panel in play, two labels in a replay."""
        # Headless capture (videos, notebooks) is the board alone.
        if self.headless:
            return
        if self.has_hud_panel:
            self._draw_hud_panel()
        else:
            self._draw_replay_hud()

    def _draw_player_card(self, rect, text_surface, player_color):
        """Draw ``text_surface`` on a dark card with a player-colour accent strip and border."""
        radius = theme.BORDER_RADIUS_SMALL
        pygame.draw.rect(self.screen, theme.HUD_CARD_BG, rect, border_radius=radius)
        accent = pygame.Rect(rect.x, rect.y, theme.HUD_ACCENT_WIDTH, rect.height)
        pygame.draw.rect(self.screen, player_color, accent, border_top_left_radius=radius, border_bottom_left_radius=radius)
        pygame.draw.rect(self.screen, player_color, rect, 2, border_radius=radius)
        self.screen.blit(text_surface, text_surface.get_rect(midleft=(accent.right + 8, rect.centery)))

    def _draw_hud_panel(self):
        """Draw the HUD panel to the right of the board."""
        panel = self.hud_rect
        pygame.draw.rect(self.screen, theme.HUD_PANEL_BG, panel)
        pygame.draw.line(self.screen, theme.HUD_PANEL_BORDER, panel.topleft, (panel.left, panel.bottom - 1), 2)

        player = self.game_state.current_player
        name = self._cached_text("hud_player", f"{self._hud_player_label} {player}", self._hud_title_font, theme.TEXT)
        self._draw_player_card(self._hud_player_card, name, PLAYER_COLORS.get(player, theme.TEXT))

        for key, caption, text, color, (x, y) in (
            ("hud_gold", self._hud_gold_caption, self._gold_text(), theme.HUD_GOLD_TEXT, self._hud_gold_pos),
            ("hud_turn", self._hud_turn_caption, self._turn_text(), theme.TEXT, self._hud_turn_pos),
        ):
            self.screen.blit(caption, (x, y))
            self.screen.blit(self._cached_text(key, text, self._hud_font, color), (x, y + caption.get_height()))

        if self.game_state.fog_of_war:
            if self.viewing_player is not None:
                badge_text = f"FOW: {self.get_fow_perspective_label()}"
                fow_label = self._cached_text("hud_fow_view", badge_text, self._hud_badge_font, theme.HUD_FOW_TEXT)
            else:
                fow_label = self._fow_label
            fow_rect = fow_label.get_rect(topleft=(self._hud_fow_pos[0] + 4, self._hud_fow_pos[1] + 2))
            fow_bg = fow_rect.inflate(8, 4)
            pygame.draw.rect(self.screen, theme.HUD_FOW_BG, fow_bg, border_radius=theme.BORDER_RADIUS_SMALL)
            pygame.draw.rect(self.screen, theme.HUD_FOW_BORDER, fow_bg, width=1, border_radius=theme.BORDER_RADIUS_SMALL)
            self.screen.blit(fow_label, fow_rect)

        mouse_pos = pygame.mouse.get_pos()
        for btn_widget in (self._end_turn_widget, self._resign_widget):
            if btn_widget is not None:
                btn_widget.draw(self.screen, hovered=btn_widget.collidepoint(mouse_pos))

    def _draw_replay_hud(self):
        """Draw the gold and turn labels over the board's top-left corner.

        A replay keeps a board-sized window (the replay player lays out its
        own controls) and takes no clicks on the board, so these stay on it.
        """
        player = self.game_state.current_player
        gold_text = f"{self._hud_player_label} {player} {self._hud_gold_label}: {self._gold_text()}"
        gold_surface = self._cached_text("gold", gold_text, self._hud_font, theme.HUD_GOLD_TEXT)
        card = pygame.Rect(5, 5, theme.HUD_ACCENT_WIDTH + gold_surface.get_width() + 16, gold_surface.get_height() + 6)
        self._draw_player_card(card, gold_surface, PLAYER_COLORS.get(player, theme.TEXT))

        turn_text = f"{self._hud_turn_label}: {self._turn_text()}"
        turn_surface = self._cached_text("turn", turn_text, self._hud_font, theme.TEXT)
        turn_rect = turn_surface.get_rect(topleft=(10, card.bottom + 5))
        turn_bg_rect = turn_rect.inflate(10, 5)

        pygame.draw.rect(self.screen, theme.HUD_TURN_BG, turn_bg_rect)
        pygame.draw.rect(self.screen, theme.HUD_TURN_BORDER, turn_bg_rect, 2)
        self.screen.blit(turn_surface, turn_rect)

    def _overlay_alpha(self, kind, signature, base_alpha):
        """Fade an overlay in over OVERLAY_FADE_MS when its target changes.

        Args:
            kind: Overlay identifier ('move', 'target', 'attack_range').
            signature: Hashable describing what the overlay currently shows;
                a change restarts the fade.
            base_alpha: Alpha once fully faded in.

        Returns:
            Alpha (0..base_alpha) to use this frame.
        """
        now = pygame.time.get_ticks()
        previous = self._overlay_anim.get(kind)
        if previous is None or previous[0] != signature:
            self._overlay_anim[kind] = (signature, now)
            return 0
        progress = (now - previous[1]) / theme.OVERLAY_FADE_MS
        if progress >= 1.0:
            return base_alpha
        return int(base_alpha * progress)

    def draw_selected_unit_highlight(self, unit):
        """Draw a pulsing highlight around the currently selected unit."""
        rect = self.tile_rect(unit.x, unit.y)
        if not rect.colliderect(self.play_area):
            return
        color = _lerp_color(theme.OVERLAY_MOVEMENT_BORDER, theme.TEXT, _pulse(theme.SELECTION_PULSE_MS))
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self.play_area)
        try:
            pygame.draw.rect(self.screen, color, rect, 3)
        finally:
            self.screen.set_clip(prev_clip)

    def draw_movement_overlay(self, unit):
        """Draw movement range overlay for a unit (fades in on selection)."""
        if not unit.can_move:
            return

        # The engine's search: terrain move costs, and the units the player
        # knows of (all of them without fog of war), so a hidden enemy neither
        # punches a hole in the overlay, revealing it, nor hides a tile the
        # engine allows.
        movement_positions = self.game_state.get_reachable_positions(unit)

        if movement_positions:
            alpha = self._overlay_alpha("move", (id(unit), unit.x, unit.y), theme.OVERLAY_MOVEMENT_ALPHA)
            self._move_overlay.set_alpha(alpha)
            prev_clip = self.screen.get_clip()
            self.screen.set_clip(self.play_area)
            try:
                for x, y in movement_positions:
                    rect = self.tile_rect(x, y)
                    if not rect.colliderect(self.play_area):
                        continue
                    self.screen.blit(self._move_overlay, rect)
                    pygame.draw.rect(self.screen, theme.OVERLAY_MOVEMENT_BORDER, rect, 1)
            finally:
                self.screen.set_clip(prev_clip)

    def draw_target_overlay(self, valid_targets):
        """
        Draw target selection overlay highlighting valid target positions.

        Args:
            valid_targets: List of unit objects that are valid targets
        """
        signature = tuple(sorted((t.x, t.y) for t in valid_targets))
        alpha = self._overlay_alpha("target", signature, theme.OVERLAY_TARGET_ALPHA)
        self._target_overlay.set_alpha(alpha)
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self.play_area)
        try:
            for target in valid_targets:
                rect = self.tile_rect(target.x, target.y)
                if not rect.colliderect(self.play_area):
                    continue
                self.screen.blit(self._target_overlay, rect)
                pygame.draw.rect(self.screen, theme.OVERLAY_TARGET_BORDER, rect, 3)
        finally:
            self.screen.set_clip(prev_clip)

    def draw_attack_range_overlay(self, positions):
        """
        Draw attack range preview overlay highlighting attackable positions.

        Args:
            positions: List of (x, y) tuples for positions that can be attacked
        """
        alpha = self._overlay_alpha("attack_range", tuple(sorted(positions)), theme.OVERLAY_ATTACK_RANGE_ALPHA)
        self._attack_range_overlay.set_alpha(alpha)
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self.play_area)
        try:
            for x, y in positions:
                rect = self.tile_rect(x, y)
                if not rect.colliderect(self.play_area):
                    continue
                self.screen.blit(self._attack_range_overlay, rect)
                pygame.draw.rect(self.screen, theme.OVERLAY_ATTACK_RANGE_BORDER, rect, 2)
        finally:
            self.screen.set_clip(prev_clip)

    def draw_unit_tooltip(self, mouse_pos):
        """
        Draw a tooltip showing unit stats when hovering over a unit.

        Args:
            mouse_pos: Tuple of (x, y) mouse position
        """
        if not self.is_point_on_board(mouse_pos):
            return

        # Convert mouse position to grid coordinates
        grid_x, grid_y = self.screen_to_grid(mouse_pos)

        # Check bounds
        if not (0 <= grid_x < self.game_state.grid.width and 0 <= grid_y < self.game_state.grid.height):
            return

        fow_player = self._get_fow_player()
        unit = self.game_state.get_unit_at_position(grid_x, grid_y)

        # Determine whether a live unit at this tile is visible to the viewer.
        show_live_unit = False
        if unit is not None and animation_key(unit) not in self._walk_steps:
            if (
                fow_player is None
                or self._is_ally_or_self(unit.player, fow_player)
                or self._get_visibility_state(unit.x, unit.y, fow_player) == VISIBLE
            ):
                show_live_unit = True

        if show_live_unit:
            # Get unit data
            unit_data = UNIT_DATA.get(unit.type, {})
            unit_name = unit_data.get("name", unit.type)

            # Build tooltip lines
            # Handle attack display - can be int or dict (for ranged units like Mage/Sorcerer)
            attack_data = unit.attack_data
            if isinstance(attack_data, dict):
                attack_str = f"{attack_data.get('adjacent', 0)}/{attack_data.get('range', 0)}"
            else:
                attack_str = str(attack_data)

            mov_line = f"MOV: {unit.movement_range}"
            if self.game_state.fog_of_war:
                tile = self.game_state.grid.get_tile(unit.x, unit.y)
                vis_range = calculate_vision_radius(unit.type, tile_type=tile.type if tile else None)
                mov_line += f"  VIS: {vis_range}"

            lines = [
                f"{unit_name} (P{unit.player})",
                f"HP: {unit.health}/{unit.max_health}",
                f"ATK: {attack_str}  DEF: {unit.defence}",
                mov_line,
            ]

            # Add status indicators
            lang = get_language()
            status_parts = []
            if unit.can_move:
                status_parts.append(lang.get("tooltip.can_move", "Can Move"))
            if unit.can_attack:
                status_parts.append(lang.get("tooltip.can_act", "Can Act"))
            if unit.is_paralyzed():
                status_parts.append(lang.get("tooltip.paralyzed", "Paralyzed ({turns})").format(turns=unit.paralyzed_turns))
            if getattr(unit, "is_hasted", False):
                status_parts.append(lang.get("tooltip.hasted", "Hasted"))
            if getattr(unit, "attack_buff_turns", 0) > 0:
                status_parts.append(f"ATK+ ({unit.attack_buff_turns})")
            if getattr(unit, "defence_buff_turns", 0) > 0:
                status_parts.append(f"DEF+ ({unit.defence_buff_turns})")

            if status_parts:
                lines.append(" | ".join(status_parts))

            # Add active ability cooldowns
            cd_parts = []
            if getattr(unit, "paralyze_cooldown", 0) > 0:
                cd_parts.append(f"Paralyze {unit.paralyze_cooldown}t")
            if getattr(unit, "haste_cooldown", 0) > 0:
                cd_parts.append(f"Haste {unit.haste_cooldown}t")
            if getattr(unit, "attack_buff_cooldown", 0) > 0:
                cd_parts.append(f"ATK+ {unit.attack_buff_cooldown}t")
            if getattr(unit, "defence_buff_cooldown", 0) > 0:
                cd_parts.append(f"DEF+ {unit.defence_buff_cooldown}t")
            if cd_parts:
                lines.append("CD: " + ", ".join(cd_parts))

            tooltip_owner = unit.player
        elif fow_player is not None and self._get_visibility_state(grid_x, grid_y, fow_player) == SHROUDED:
            vis_map = self.game_state.visibility_maps.get(fow_player)
            snap = vis_map.last_seen_units.get((grid_x, grid_y)) if vis_map is not None else None
            if snap is None or self._is_ally_or_self(snap.owner, fow_player):
                return
            lang = get_language()
            unit_name = UNIT_DATA.get(snap.unit_type, {}).get("name", snap.unit_type)
            lines = [
                f"{unit_name} (P{snap.owner}) {lang.get('tooltip.last_seen', '[Last Seen]')}",
                f"HP: {snap.health}/{snap.max_health}",
                lang.get("tooltip.seen_on_turn", "Seen on Turn {turn}").format(turn=snap.turn_seen + 1),
            ]
            tooltip_owner = snap.owner
        else:
            return

        # Render the lines through a cache: re-render only when the hovered
        # unit (or its stats) changes, not on every mouse-motion frame.
        player_color = PLAYER_COLORS.get(tooltip_owner, theme.TEXT)
        font = get_font(20)
        cache_key = (tuple(lines), tooltip_owner)
        if self._tooltip_cache is not None and self._tooltip_cache[0] == cache_key:
            line_surfaces = self._tooltip_cache[1]
        else:
            line_surfaces = [
                font.render(line, True, player_color if i == 0 else theme.TEXT_SECONDARY) for i, line in enumerate(lines)
            ]
            self._tooltip_cache = (cache_key, line_surfaces)

        padding = 8
        line_height = font.get_linesize()
        max_width = max(surface.get_width() for surface in line_surfaces)

        tooltip_width = max_width + 2 * padding
        tooltip_height = len(lines) * line_height + 2 * padding

        # Position tooltip near mouse but avoid going off-screen
        tooltip_x = mouse_pos[0] + 15
        tooltip_y = mouse_pos[1] + 15

        screen_width = self.screen.get_width()
        screen_height = self.screen.get_height()

        if tooltip_x + tooltip_width > screen_width:
            tooltip_x = mouse_pos[0] - tooltip_width - 5
        if tooltip_y + tooltip_height > screen_height:
            tooltip_y = mouse_pos[1] - tooltip_height - 5

        # Ensure tooltip stays on screen
        tooltip_x = max(5, tooltip_x)
        tooltip_y = max(5, tooltip_y)

        # Draw tooltip background
        tooltip_rect = pygame.Rect(tooltip_x, tooltip_y, tooltip_width, tooltip_height)
        pygame.draw.rect(self.screen, theme.TOOLTIP_BG, tooltip_rect, border_radius=6)

        # Draw player-colored border
        pygame.draw.rect(self.screen, player_color, tooltip_rect, width=2, border_radius=6)

        # Draw text lines
        for i, text_surface in enumerate(line_surfaces):
            text_y = tooltip_y + padding + i * line_height
            self.screen.blit(text_surface, (tooltip_x + padding, text_y))

    def spawn_floating_text(
        self,
        grid_x: int,
        grid_y: int,
        text: str,
        color: tuple[int, int, int] = theme.COMBAT_DAMAGE_TEXT,
        duration_ms: int = theme.COMBAT_FLOAT_DURATION_MS,
        offset_y: int = 0,
    ) -> None:
        """Queue a floating combat/status text label rising from ``(grid_x, grid_y)``."""
        self._floating_texts.append(
            _FloatingText(
                grid_x=int(grid_x),
                grid_y=int(grid_y),
                text=str(text),
                color=color,
                start_ms=pygame.time.get_ticks(),
                duration_ms=max(1, int(duration_ms)),
                offset_y=int(offset_y),
            )
        )

    def trigger_hit_flash(
        self,
        grid_x: int,
        grid_y: int,
        color: tuple[int, int, int] = theme.COMBAT_HIT_FLASH,
        duration_ms: int = theme.COMBAT_FLASH_DURATION_MS,
    ) -> None:
        """Queue a brief translucent hit flash over logical tile ``(grid_x, grid_y)``."""
        self._hit_flashes.append(
            _HitFlash(
                grid_x=int(grid_x),
                grid_y=int(grid_y),
                color=color,
                start_ms=pygame.time.get_ticks(),
                duration_ms=max(1, int(duration_ms)),
            )
        )

    def show_turn_banner(
        self,
        player: int,
        turn_number: int,
        duration_ms: int = theme.TURN_BANNER_DURATION_MS,
    ) -> None:
        """Show a transient ``Player N — Turn T`` phase banner across the play area."""
        self._turn_banner = (int(player), int(turn_number), pygame.time.get_ticks(), max(1, int(duration_ms)))

    def emit_action_feedback(self, record: dict) -> None:
        """Spawn FOW-safe floating combat text and hit flashes from a ``GameState.action_history`` record."""
        if not isinstance(record, dict):
            return
        action_type = record.get("type")
        fow_player = self._get_fow_player()

        def visible_xy(pos) -> tuple[int, int] | None:
            if not pos or len(pos) < 2:
                return None
            x, y = int(pos[0]), int(pos[1])
            if not (0 <= x < self.game_state.grid.width and 0 <= y < self.game_state.grid.height):
                return None
            if fow_player is not None and self._get_visibility_state(x, y, fow_player) != VISIBLE:
                return None
            return (x, y)

        if action_type == "attack":
            tpos = visible_xy(record.get("target_pos"))
            apos = visible_xy(record.get("attacker_pos"))
            damage = int(record.get("damage", 0) or 0)
            counter_damage = int(record.get("counter_damage", 0) or 0)
            if damage > 0 and tpos is not None:
                suffix = "!" if (record.get("charge_bonus") or record.get("flank_bonus")) else ""
                self.spawn_floating_text(tpos[0], tpos[1], f"-{damage}{suffix}", theme.COMBAT_DAMAGE_TEXT)
                self.trigger_hit_flash(tpos[0], tpos[1], theme.COMBAT_HIT_FLASH)
            if apos is not None:
                if record.get("evade"):
                    self.spawn_floating_text(apos[0], apos[1], "EVADE!", theme.STATUS_HASTE, offset_y=-6)
                elif counter_damage > 0:
                    self.spawn_floating_text(apos[0], apos[1], f"-{counter_damage}", theme.COMBAT_COUNTER_TEXT, offset_y=-6)
                    self.trigger_hit_flash(apos[0], apos[1], theme.COMBAT_COUNTER_TEXT)

        elif action_type == "heal":
            tpos = visible_xy(record.get("target_pos"))
            amount = int(record.get("amount", 0) or 0)
            if amount > 0 and tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], f"+{amount}", theme.COMBAT_HEAL_TEXT)
                self.trigger_hit_flash(tpos[0], tpos[1], theme.COMBAT_HEAL_TEXT)

        elif action_type == "paralyze":
            tpos = visible_xy(record.get("target_pos"))
            if tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], "PARALYZED", theme.STATUS_PARALYSIS_TINT)
                self.trigger_hit_flash(tpos[0], tpos[1], theme.STATUS_PARALYSIS_TINT)

        elif action_type == "cure":
            tpos = visible_xy(record.get("target_pos"))
            if tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], "CURED", theme.COMBAT_HEAL_TEXT)

        elif action_type == "haste":
            tpos = visible_xy(record.get("target_pos"))
            if tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], "HASTE!", theme.STATUS_HASTE)

        elif action_type == "attack_buff":
            tpos = visible_xy(record.get("target_pos"))
            if tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], "ATK+", theme.STATUS_ATTACK_BUFF)

        elif action_type == "defence_buff":
            tpos = visible_xy(record.get("target_pos"))
            if tpos is not None:
                self.spawn_floating_text(tpos[0], tpos[1], "DEF+", theme.STATUS_DEFENCE_BUFF)

        elif action_type == "seize":
            pos = visible_xy(record.get("position"))
            if pos is not None:
                label = "CAPTURED!" if record.get("captured") else "SEIZE"
                self.spawn_floating_text(pos[0], pos[1], label, theme.COMBAT_CAPTURE_TEXT)
                if record.get("captured"):
                    self.trigger_hit_flash(pos[0], pos[1], theme.COMBAT_CAPTURE_TEXT)

    def _draw_combat_effects(self) -> None:
        """Draw active hit flashes and rising floating combat numbers, pruning expired entries."""
        now = pygame.time.get_ticks()
        ts = self.effective_tile_size

        active_flashes: list[_HitFlash] = []
        for flash in self._hit_flashes:
            elapsed = now - flash.start_ms
            if elapsed < 0 or elapsed >= flash.duration_ms:
                continue
            active_flashes.append(flash)
            rect = self.tile_rect(flash.grid_x, flash.grid_y)
            if not rect.colliderect(self.play_area):
                continue
            progress = elapsed / flash.duration_ms
            alpha = int(175 * (1.0 - progress))
            overlay = pygame.Surface((ts, ts), pygame.SRCALPHA)
            overlay.fill((*flash.color[:3], alpha))
            self.screen.blit(overlay, rect.topleft)
        self._hit_flashes = active_flashes

        active_texts: list[_FloatingText] = []
        font = get_font(max(16, 18 * self.zoom))
        for item in self._floating_texts:
            elapsed = now - item.start_ms
            if elapsed < 0 or elapsed >= item.duration_ms:
                continue
            active_texts.append(item)
            rect = self.tile_rect(item.grid_x, item.grid_y)
            if not rect.colliderect(self.play_area):
                continue
            progress = elapsed / item.duration_ms
            rise = int(round(progress * (ts * 0.85)))
            alpha = 255 if progress < 0.65 else max(0, int(255 * (1.0 - (progress - 0.65) / 0.35)))
            fg = font.render(item.text, True, item.color)
            shadow = font.render(item.text, True, (0, 0, 0))
            fg.set_alpha(alpha)
            shadow.set_alpha(alpha)
            pos = fg.get_rect(centerx=rect.centerx, centery=rect.top + ts // 4 - rise + item.offset_y)
            self.screen.blit(shadow, (pos.x + 1, pos.y + 1))
            self.screen.blit(fg, pos)
        self._floating_texts = active_texts

    def _draw_turn_banner(self) -> None:
        """Draw the transient ``Player N — Turn T`` phase banner across the play area."""
        if self._turn_banner is None:
            return
        player, turn_number, start_ms, duration_ms = self._turn_banner
        elapsed = pygame.time.get_ticks() - start_ms
        if elapsed < 0 or elapsed >= duration_ms:
            self._turn_banner = None
            return

        # Smooth fade in (first 160ms) and fade out (last 350ms)
        if elapsed < 160:
            alpha_scale = elapsed / 160.0
        elif elapsed > duration_ms - 350:
            alpha_scale = max(0.0, (duration_ms - elapsed) / 350.0)
        else:
            alpha_scale = 1.0

        lang = get_language()
        player_label = lang.get("player", "Player")
        turn_label = lang.get("turn", "Turn")
        banner_text = f"{player_label} {player} — {turn_label} {turn_number + 1}"
        player_color = PLAYER_COLORS.get(player, theme.SELECTED)

        title_font = get_display_font(theme.FONT_SIZE_HEADING)
        max_w = max(120, self.play_area.width - 48)
        text_surf = title_font.render(ellipsize(banner_text, title_font, max_w), True, theme.TEXT)

        bar_w = min(self.play_area.width - 24, max(220, text_surf.get_width() + 56))
        bar_h = text_surf.get_height() + 20
        bar_rect = pygame.Rect(0, 0, bar_w, bar_h)
        bar_rect.center = (self.play_area.centerx, max(bar_h // 2 + 12, self.play_area.height // 5))

        panel = pygame.Surface(bar_rect.size, pygame.SRCALPHA)
        bg_alpha = int(215 * alpha_scale)
        border_alpha = int(255 * alpha_scale)
        pygame.draw.rect(panel, (*theme.PANEL_BG, bg_alpha), panel.get_rect(), border_radius=theme.BORDER_RADIUS)
        accent = pygame.Rect(0, 0, theme.HUD_ACCENT_WIDTH, bar_h)
        pygame.draw.rect(
            panel,
            (*player_color[:3], border_alpha),
            accent,
            border_top_left_radius=theme.BORDER_RADIUS,
            border_bottom_left_radius=theme.BORDER_RADIUS,
        )
        pygame.draw.rect(
            panel,
            (*player_color[:3], border_alpha),
            panel.get_rect(),
            width=2,
            border_radius=theme.BORDER_RADIUS,
        )
        text_surf.set_alpha(border_alpha)
        panel.blit(text_surf, text_surf.get_rect(center=(bar_w // 2 + 2, bar_h // 2)))
        self.screen.blit(panel, bar_rect.topleft)

    def _pinned_card_pos(self, size: tuple[int, int], attacker, target) -> tuple[int, int]:
        """Top-left corner for a card about ``target`` that hides neither it nor ``attacker``.

        The card goes beside the two units, on the target's side if there is
        room, and stays in the play area even if they are panned out of view.
        """
        gap = 8
        area = self.play_area.inflate(-10, -10)
        tile = self.tile_rect(target.x, target.y)
        both = tile.union(self.tile_rect(attacker.x, attacker.y))
        card = pygame.Rect(tile.topleft, size)

        right, left = both.right + gap, both.left - gap - card.width
        below, above = both.bottom + gap, both.top - gap - card.height
        level = max(area.top, min(tile.top, area.bottom - card.height))
        aligned = max(area.left, min(tile.left, area.right - card.width))
        sides = [(left, level), (right, level)] if attacker.x > target.x else [(right, level), (left, level)]
        for card.topleft in (*sides, (aligned, below), (aligned, above)):
            if area.contains(card):
                return card.topleft

        # No side has room (a tiny window, or both units out of view).
        x, y = sides[0]
        return max(area.left, min(x, area.right - card.width)), max(area.top, min(y, area.bottom - card.height))

    def draw_battle_forecast(self, attacker, action: dict, mouse_pos: tuple[int, int], *, target=None) -> bool:
        """Draw a combat or targeted-ability forecast card when hovering a valid target.

        Args:
            attacker: The acting unit.
            action: The action being aimed, with its ``type`` and ``targets``.
            mouse_pos: Pointer position; the card is drawn beside it.
            target: Draw the card for this unit wherever the pointer is (for an
                action with only one possible target). It is placed clear of
                both units and also names the keys that confirm and go back.

        Returns:
            ``True`` if a forecast card was drawn (caller should suppress the plain
            unit tooltip so the two cards never overlap), ``False`` otherwise.
        """
        if attacker is None or not action:
            return False

        pinned = target is not None
        if not pinned:
            if not self.is_point_on_board(mouse_pos):
                return False
            grid_x, grid_y = self.screen_to_grid(mouse_pos)
            if not (0 <= grid_x < self.game_state.grid.width and 0 <= grid_y < self.game_state.grid.height):
                return False
            targets = action.get("targets") or []
            target = next((u for u in targets if u.x == grid_x and u.y == grid_y), None)
            if target is None:
                return False

        action_type = action.get("type", "")
        lang = get_language()
        atk_name = UNIT_DATA.get(attacker.type, {}).get("name", attacker.type)
        tgt_name = UNIT_DATA.get(target.type, {}).get("name", target.type)

        # (text, color) pairs
        rows: list[tuple[str, tuple[int, int, int]]] = []
        border_color = theme.OVERLAY_TARGET_BORDER

        if action_type == "attack":
            forecast = GameMechanics.preview_attack(
                attacker,
                target,
                grid=self.game_state.grid,
                units=self.game_state.units,
                damage_model=getattr(self.game_state, "damage_model", "flat"),
                teams=getattr(self.game_state, "teams", None),
            )
            rows.append((f"{atk_name} vs {tgt_name}", theme.SELECTED))
            dmg = forecast["damage"]
            hp_after = forecast["target_hp_after"]
            lethal_word = lang.get("forecast.lethal", "LETHAL!")
            lethal_tag = f"  {lethal_word}" if forecast["target_lethal"] else ""
            dmg_color = theme.FORECAST_LETHAL if forecast["target_lethal"] else theme.COMBAT_DAMAGE_TEXT
            rows.append((f"DMG: -{dmg} ({target.health}->{hp_after}){lethal_tag}", dmg_color))

            ctr = forecast["counter_damage"]
            if ctr > 0:
                atk_after = forecast["attacker_hp_after"]
                ctr_lethal = f"  {lethal_word}" if forecast["attacker_lethal"] else ""
                ctr_color = theme.FORECAST_LETHAL if forecast["attacker_lethal"] else theme.COMBAT_COUNTER_TEXT
                rows.append((f"CTR: -{ctr} ({attacker.health}->{atk_after}){ctr_lethal}", ctr_color))
                if forecast["evade_chance"] > 0:
                    rows.append((f"Evade: {int(round(forecast['evade_chance'] * 100))}%", theme.STATUS_HASTE))
            else:
                rows.append((lang.get("forecast.no_counter", "CTR: None"), theme.TEXT_MUTED))

            mods = []
            if forecast["charge_bonus"]:
                mods.append(f"Charge +{round(CHARGE_BONUS * 100)}%")
            if forecast["flank_bonus"]:
                mods.append(f"Flank +{round(FLANK_BONUS * 100)}%")
            if forecast["attack_buff"]:
                mods.append("ATK+")
            if forecast["defence_buff"]:
                mods.append("DEF+")
            if mods:
                rows.append((" | ".join(mods), theme.TEXT_SECONDARY))
        elif action_type == "heal":
            border_color = theme.COMBAT_HEAL_TEXT
            new_hp = min(target.max_health, target.health + HEAL_AMOUNT)
            rows.append((f"Heal -> {tgt_name}", theme.COMBAT_HEAL_TEXT))
            rows.append((f"+{new_hp - target.health} HP ({target.health}->{new_hp})", theme.TEXT_SECONDARY))
        elif action_type == "paralyze":
            border_color = theme.STATUS_PARALYSIS_TINT
            rows.append((f"Paralyze -> {tgt_name}", theme.STATUS_PARALYSIS_TINT))
            rows.append((f"Stuns for {PARALYZE_DURATION} turns", theme.TEXT_SECONDARY))
        elif action_type == "cure":
            border_color = theme.COMBAT_HEAL_TEXT
            rows.append((f"Cure -> {tgt_name}", theme.COMBAT_HEAL_TEXT))
            rows.append(("Removes Paralysis", theme.TEXT_SECONDARY))
        elif action_type == "haste":
            border_color = theme.STATUS_HASTE
            rows.append((f"Haste -> {tgt_name}", theme.STATUS_HASTE))
            rows.append(("Grants extra action", theme.TEXT_SECONDARY))
        elif action_type == "attack_buff":
            border_color = theme.STATUS_ATTACK_BUFF
            pct = int(round(SORCERER_ATTACK_BUFF_AMOUNT * 100))
            rows.append((f"Attack Buff -> {tgt_name}", theme.STATUS_ATTACK_BUFF))
            rows.append((f"+{pct}% Attack damage", theme.TEXT_SECONDARY))
        elif action_type == "defence_buff":
            border_color = theme.STATUS_DEFENCE_BUFF
            pct = int(round(SORCERER_DEFENCE_BUFF_AMOUNT * 100))
            rows.append((f"Defence Buff -> {tgt_name}", theme.STATUS_DEFENCE_BUFF))
            rows.append((f"-{pct}% Incoming damage", theme.TEXT_SECONDARY))
        else:
            return False

        if pinned:
            rows.append((lang.get("forecast.confirm_hint", "Enter: Confirm   Esc: Back"), theme.TEXT_MUTED))

        font = get_font(20)
        cache_key = (tuple(rows), border_color)
        if self._forecast_cache is not None and self._forecast_cache[0] == cache_key:
            surfaces = self._forecast_cache[1]
        else:
            surfaces = [font.render(text, True, color) for text, color in rows]
            self._forecast_cache = (cache_key, surfaces)

        padding = 8
        line_height = font.get_linesize()
        card_w = max(s.get_width() for s in surfaces) + 2 * padding
        card_h = len(surfaces) * line_height + 2 * padding

        if pinned:
            card_x, card_y = self._pinned_card_pos((card_w, card_h), attacker, target)
        else:
            card_x = mouse_pos[0] + 16
            card_y = mouse_pos[1] + 16
            sw, sh = self.screen.get_size()
            if card_x + card_w > sw:
                card_x = mouse_pos[0] - card_w - 8
            if card_y + card_h > sh:
                card_y = mouse_pos[1] - card_h - 8
            card_x = max(5, card_x)
            card_y = max(5, card_y)

        card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
        pygame.draw.rect(self.screen, theme.TOOLTIP_BG, card_rect, border_radius=6)
        pygame.draw.rect(self.screen, border_color, card_rect, width=2, border_radius=6)
        for i, surf in enumerate(surfaces):
            self.screen.blit(surf, (card_x + padding, card_y + padding + i * line_height))
        return True

    def draw_terrain_info(self, mouse_pos: tuple[int, int]) -> bool:
        """Draw a compact FOW-safe terrain readout card in the HUD panel for the hovered tile.

        Skips unexplored tiles under Fog of War and hides live structure HP/ownership
        when a tile is shrouded. Returns ``True`` if a card was rendered.
        """
        self._last_terrain_info_rect = pygame.Rect(0, 0, 0, 0)
        if not self.has_hud_panel or not self.is_point_on_board(mouse_pos):
            return False

        grid_x, grid_y = self.screen_to_grid(mouse_pos)
        if not (0 <= grid_x < self.game_state.grid.width and 0 <= grid_y < self.game_state.grid.height):
            return False

        fow_player = self._get_fow_player()
        vis_state = self._get_visibility_state(grid_x, grid_y, fow_player)
        if vis_state == UNEXPLORED:
            return False

        pad = theme.HUD_PANEL_PADDING
        top = self._hud_fow_pos[1] + self._fow_label.get_height() + 18
        bottom = self.end_turn_button.top - 12
        avail_h = bottom - top
        if avail_h < 48:
            return False

        lang = get_language()
        tile = self.game_state.grid.tiles[grid_y][grid_x]
        raw_name = TILE_TYPES.get(tile.type, "TERRAIN").replace("_", " ").title()
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"{raw_name} ({grid_x},{grid_y})", theme.TEXT),
        ]

        if tile.is_walkable():
            terrain_rules = getattr(self.game_state, "terrain_rules", None)
            move_costs = getattr(terrain_rules, "move_costs", None) or {}
            cost = move_costs.get(tile.type, 1)
            cost_str = str(int(cost)) if float(cost).is_integer() else f"{cost:.1f}"
            lines.append((lang.get("terrain.move_cost", "Move: {cost}").format(cost=cost_str), theme.TEXT_SECONDARY))
        else:
            lines.append((lang.get("terrain.impassable", "Impassable"), theme.TEXT_MUTED))

        if tile.type == "m":
            note = "Archer +1 Rng"
            if self.game_state.fog_of_war:
                note += ", +1 Vis"
            lines.append((note, theme.TITLE))
        elif tile.type == "f":
            note = "Rogue +15% Evade"
            terrain_rules = getattr(self.game_state, "terrain_rules", None)
            if getattr(terrain_rules, "forest_concealment", False):
                note += ", Conceal"
            lines.append((note, theme.STATUS_VALID))
        elif tile.is_capturable():
            shown_owner = self._shown_structure_owner(tile, fow_player)
            income_map = {"h": HEADQUARTERS_INCOME, "b": BUILDING_INCOME, "t": TOWER_INCOME}
            income = income_map.get(tile.type, 0)
            owner_str = f"P{shown_owner}" if shown_owner else lang.get("terrain.neutral", "Neutral")
            owner_color = PLAYER_COLORS.get(shown_owner, theme.TEXT_NEUTRAL) if shown_owner else theme.TEXT_NEUTRAL
            lines.append((f"{owner_str}  +{income}g", owner_color))
            if vis_state == VISIBLE and tile.health is not None and tile.max_health:
                lines.append((f"HP: {tile.health}/{tile.max_health}", theme.HUD_GOLD_TEXT))

        font = get_font(theme.FONT_SIZE_CAPTION)
        line_h = font.get_linesize()
        card_w = theme.HUD_PANEL_WIDTH - 2 * pad
        inner_w = card_w - 14
        max_lines = max(1, (avail_h - 12) // line_h)
        shown_lines = lines[:max_lines]
        card_h = len(shown_lines) * line_h + 12
        card_rect = pygame.Rect(self.hud_rect.x + pad, top, card_w, card_h)
        self._last_terrain_info_rect = card_rect

        pygame.draw.rect(self.screen, theme.HUD_CARD_BG, card_rect, border_radius=theme.BORDER_RADIUS_SMALL)
        pygame.draw.rect(self.screen, theme.PANEL_BORDER, card_rect, width=1, border_radius=theme.BORDER_RADIUS_SMALL)
        for i, (text, color) in enumerate(shown_lines):
            clipped = ellipsize(text, font, inner_w)
            surf = font.render(clipped, True, color)
            self.screen.blit(surf, (card_rect.x + 7, card_rect.y + 6 + i * line_h))
        return True

    def get_rgb_array(self):
        """Get the current screen as RGB array."""
        # array3d copies and does not lock the surface; pixels3d returns a
        # locked view that can silently block subsequent blits.
        return np.transpose(pygame.surfarray.array3d(self.screen), axes=(1, 0, 2))

    def update_unit_animation_from_movement(self, unit, from_pos, to_pos):
        """
        Update unit animation based on movement direction.

        Args:
            unit: Unit object
            from_pos: Tuple (x, y) of starting position
            to_pos: Tuple (x, y) of ending position
        """
        if self.animator:
            self.animator.update_unit_state_from_movement(unit, from_pos, to_pos)

    def set_unit_idle(self, unit):
        """Set a unit to idle animation state."""
        if self.animator:
            self.animator.set_idle(unit)

    def queue_movement_path_animation(self, unit, path):
        """
        Walk ``unit``'s sprite along the path of the move it just made.

        The engine has already moved the unit; only its drawing follows the
        path, one tile per ``theme.UNIT_WALK_MS_PER_TILE``, facing the way
        each step goes (left, right, up, down), and it stands idle on
        arrival. A new walk replaces one the unit is still on.

        Args:
            unit: Unit object
            path: List of (x, y) positions from its start tile to the tile
                it stopped on (``GameState.move_listeners`` give this)

        Returns:
            True if the walk is one the viewer sees at least part of (their
            own unit, or an enemy stepping between tiles in their sight);
            False if there is nothing to watch, or no step at all.
        """
        path = [tuple(tile) for tile in path]
        if len(path) < 2:
            return False
        key = animation_key(unit)
        walk = self._walks[key] = _Walk(unit, path, pygame.time.get_ticks())
        self._walk_steps[key] = walk.step_at(walk.start_ms)
        self.update_unit_animation_from_movement(unit, path[0], path[1])

        fow_player = self._get_fow_player()
        if fow_player is None or self._is_ally_or_self(unit.player, fow_player):
            return True
        return any(
            self._get_visibility_state(*a, fow_player) == VISIBLE and self._get_visibility_state(*b, fow_player) == VISIBLE
            for a, b in zip(path, path[1:])
        )

    def is_unit_moving(self, unit):
        """Whether ``unit``'s sprite is still walking its last move."""
        walk = self._walks.get(animation_key(unit))
        return walk is not None and pygame.time.get_ticks() < walk.end_ms

    def _update_walks(self):
        """Move each walking sprite on to this frame's step, facing its way; stand arrived ones idle."""
        now = pygame.time.get_ticks()
        self._walk_steps.clear()
        for key, walk in list(self._walks.items()):
            step = walk.step_at(now)
            if step is None:
                del self._walks[key]
                self.set_unit_idle(walk.unit)
            else:
                self._walk_steps[key] = step
                self.update_unit_animation_from_movement(walk.unit, step[0], step[1])

    def cleanup_unit_animation(self, unit):
        """Clean up animation data for a removed unit."""
        key = animation_key(unit)
        self._walks.pop(key, None)
        self._walk_steps.pop(key, None)
        if self.animator:
            self.animator.cleanup_unit(unit)

    def _forget_removed_units(self):
        """Clean up the animation data of every unit gone from the game since the last frame.

        Units die in combat or leave with an eliminated player inside the
        engine, which the renderer only notices by their absence.
        """
        live = {animation_key(unit): unit for unit in self.game_state.units}
        gone = {key: unit for key, unit in self._known_units.items() if key not in live}
        # A unit can also move and die between two frames (a bot's turn)
        gone.update((key, walk.unit) for key, walk in self._walks.items() if key not in live)
        for unit in gone.values():
            self.cleanup_unit_animation(unit)
        self._known_units = live

    def toggle_fow_perspective(self):
        """Cycle between player perspectives and omniscient view (for replays/spectating)."""
        if not self.game_state.fog_of_war:
            return None

        if self.viewing_player in (None, FOW_OMNISCIENT):
            self.viewing_player = 1
        elif self.viewing_player < self.game_state.num_players:
            self.viewing_player += 1
        else:
            self.viewing_player = FOW_OMNISCIENT  # Omniscient view
        return self.viewing_player

    def refresh_ui(self):
        """Reload sprites, localized HUD labels, and cached text after settings change."""
        self.settings = get_settings()
        self.reload_sprites()
        self._setup_ui_elements()
        self._text_cache.clear()
        self._tooltip_cache = None
        self._forecast_cache = None
        self._letter_cache.clear()

    def present(self):
        """Show the frame ``render()`` drew, for a caller with no event loop of its own.

        The game loop flips the display itself, after drawing its overlays,
        and handles the events; a Gymnasium env in ``human`` mode does
        neither. Pumping the event queue keeps the window responsive.
        """
        pygame.event.pump()
        pygame.display.flip()

    def close(self):
        """Close the renderer."""
        pygame.quit()
