"""
Cross-platform UI icons module.

Generates simple geometric icons programmatically using pygame drawing,
ensuring consistent appearance across Windows, macOS, and Linux.
"""

import math
from collections.abc import Callable
from typing import Any

import pygame

ColorRGB = tuple[int, int, int]
ColorRGBA = tuple[int, int, int, int]

# Icon cache to avoid regenerating icons
_icon_cache: dict[tuple[Any, ...], pygame.Surface] = {}
_quit_hook_registered = False


def _clear_cache_on_quit() -> None:
    """Drop cached surfaces when pygame shuts down so they aren't reused stale."""
    global _quit_hook_registered
    _icon_cache.clear()
    _quit_hook_registered = False


def _ensure_pygame_init() -> None:
    """Ensure pygame is initialized and register cache cleanup on quit."""
    global _quit_hook_registered
    if not pygame.get_init():
        pygame.init()
    if not _quit_hook_registered:
        pygame.register_quit(_clear_cache_on_quit)
        _quit_hook_registered = True


def _cached_icon(
    name: str,
    size: int,
    color: ColorRGB,
    bg_color: ColorRGBA,
    draw_fn: Callable[[pygame.Surface], None],
    *extra_key: Any,
) -> pygame.Surface:
    """Return a cached icon surface, drawing and caching it on first request."""
    cache_key = (name, size, color, bg_color, *extra_key)
    cached = _icon_cache.get(cache_key)
    if cached is not None:
        return cached

    _ensure_pygame_init()
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    surface.fill(bg_color)
    draw_fn(surface)
    _icon_cache[cache_key] = surface
    return surface


def get_arrow_up_icon(size: int = 16, color: ColorRGB = (200, 180, 100), bg_color: ColorRGBA = (0, 0, 0, 0)) -> pygame.Surface:
    """
    Generate an upward-pointing arrow icon.

    Args:
        size: Icon size in pixels (square)
        color: Arrow color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the arrow icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 6
        points = [(size // 2, padding), (padding, size - padding), (size - padding, size - padding)]
        pygame.draw.polygon(surface, color, points)

    return _cached_icon("arrow_up", size, color, bg_color, _draw)


def get_arrow_down_icon(
    size: int = 16, color: ColorRGB = (200, 180, 100), bg_color: ColorRGBA = (0, 0, 0, 0)
) -> pygame.Surface:
    """
    Generate a downward-pointing arrow icon.

    Args:
        size: Icon size in pixels (square)
        color: Arrow color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the arrow icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 6
        points = [(size // 2, size - padding), (padding, padding), (size - padding, padding)]
        pygame.draw.polygon(surface, color, points)

    return _cached_icon("arrow_down", size, color, bg_color, _draw)


def get_checkmark_icon(
    size: int = 16,
    color: ColorRGB = (50, 200, 50),
    bg_color: ColorRGBA = (0, 0, 0, 0),
    thickness: int = 0,
) -> pygame.Surface:
    """
    Generate a checkmark icon.

    Args:
        size: Icon size in pixels (square)
        color: Checkmark color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)
        thickness: Line thickness (0 = auto based on size)

    Returns:
        pygame.Surface with the checkmark icon
    """

    def _draw(surface: pygame.Surface) -> None:
        line_thickness = thickness if thickness > 0 else max(2, size // 6)
        padding = size // 5
        start = (padding, size // 2)
        middle = (size * 2 // 5, size - padding)
        end = (size - padding, padding)
        pygame.draw.line(surface, color, start, middle, line_thickness)
        pygame.draw.line(surface, color, middle, end, line_thickness)

    return _cached_icon("checkmark", size, color, bg_color, _draw, thickness)


def get_x_icon(
    size: int = 16,
    color: ColorRGB = (200, 50, 50),
    bg_color: ColorRGBA = (0, 0, 0, 0),
    thickness: int = 0,
) -> pygame.Surface:
    """
    Generate an X (cross) icon.

    Args:
        size: Icon size in pixels (square)
        color: X color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)
        thickness: Line thickness (0 = auto based on size)

    Returns:
        pygame.Surface with the X icon
    """

    def _draw(surface: pygame.Surface) -> None:
        line_thickness = thickness if thickness > 0 else max(2, size // 6)
        padding = size // 5
        pygame.draw.line(surface, color, (padding, padding), (size - padding, size - padding), line_thickness)
        pygame.draw.line(surface, color, (size - padding, padding), (padding, size - padding), line_thickness)

    return _cached_icon("x", size, color, bg_color, _draw, thickness)


def get_play_icon(size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)) -> pygame.Surface:
    """
    Generate a play icon (right-pointing triangle).

    Args:
        size: Icon size in pixels (square)
        color: Icon color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the play icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 5
        points = [(padding, padding), (padding, size - padding), (size - padding, size // 2)]
        pygame.draw.polygon(surface, color, points)

    return _cached_icon("play", size, color, bg_color, _draw)


def get_pause_icon(size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)) -> pygame.Surface:
    """
    Generate a pause icon (two vertical bars).

    Args:
        size: Icon size in pixels (square)
        color: Icon color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the pause icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 5
        bar_width = size // 5
        bar_height = size - 2 * padding
        gap = size // 5
        left_bar_x = (size - 2 * bar_width - gap) // 2
        pygame.draw.rect(surface, color, pygame.Rect(left_bar_x, padding, bar_width, bar_height))
        pygame.draw.rect(surface, color, pygame.Rect(left_bar_x + bar_width + gap, padding, bar_width, bar_height))

    return _cached_icon("pause", size, color, bg_color, _draw)


def get_arrow_left_icon(
    size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)
) -> pygame.Surface:
    """
    Generate a left-pointing arrow icon.

    Args:
        size: Icon size in pixels (square)
        color: Arrow color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the arrow icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 5
        points = [(size - padding, padding), (size - padding, size - padding), (padding, size // 2)]
        pygame.draw.polygon(surface, color, points)

    return _cached_icon("arrow_left", size, color, bg_color, _draw)


def get_arrow_right_icon(
    size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)
) -> pygame.Surface:
    """
    Generate a right-pointing arrow icon.

    Args:
        size: Icon size in pixels (square)
        color: Arrow color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the arrow icon
    """
    return get_play_icon(size, color, bg_color)


def get_restart_icon(
    size: int = 16,
    color: ColorRGB = (255, 255, 255),
    bg_color: ColorRGBA = (0, 0, 0, 0),
    thickness: int = 0,
) -> pygame.Surface:
    """
    Generate a restart/refresh icon (circular arrow).

    Args:
        size: Icon size in pixels (square)
        color: Icon color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)
        thickness: Line thickness (0 = auto based on size)

    Returns:
        pygame.Surface with the restart icon
    """

    def _draw(surface: pygame.Surface) -> None:
        line_thickness = thickness if thickness > 0 else max(2, size // 7)
        padding = size // 5
        center_x = size // 2
        center_y = size // 2
        radius = (size // 2) - padding

        # Arrowhead pointing clockwise at top-right of the circle
        arrow_angle = 45
        arrow_angle_rad = math.radians(arrow_angle)
        arrow_tip_x = center_x + radius * math.cos(arrow_angle_rad)
        arrow_tip_y = center_y - radius * math.sin(arrow_angle_rad)

        arrow_dir_rad = math.radians(arrow_angle - 90)
        arrow_len = size // 3
        arrow_width = size // 3
        base_center_x = arrow_tip_x - arrow_len * 0.7 * math.cos(arrow_dir_rad)
        base_center_y = arrow_tip_y + arrow_len * 0.7 * math.sin(arrow_dir_rad)

        perp_rad = arrow_dir_rad + math.pi / 2
        wing1 = (
            base_center_x + arrow_width * 0.5 * math.cos(perp_rad),
            base_center_y - arrow_width * 0.5 * math.sin(perp_rad),
        )
        wing2 = (
            base_center_x - arrow_width * 0.5 * math.cos(perp_rad),
            base_center_y + arrow_width * 0.5 * math.sin(perp_rad),
        )
        pygame.draw.polygon(surface, color, [(arrow_tip_x, arrow_tip_y), wing1, wing2])

        # Circular arc wrapping around into the arrowhead
        arc_start_angle = arrow_angle + 25
        arc_end_angle = arrow_angle + 320
        num_segments = 32
        points = []
        for i in range(num_segments + 1):
            angle_rad = math.radians(arc_start_angle + (arc_end_angle - arc_start_angle) * i / num_segments)
            points.append((center_x + radius * math.cos(angle_rad), center_y - radius * math.sin(angle_rad)))

        if len(points) >= 2:
            pygame.draw.lines(surface, color, False, points, line_thickness)
            half_thick = line_thickness // 2
            for px, py in points:
                pygame.draw.circle(surface, color, (int(px), int(py)), half_thick)

    return _cached_icon("restart", size, color, bg_color, _draw, thickness)


def get_skip_back_icon(
    size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)
) -> pygame.Surface:
    """
    Generate a skip back icon (vertical bar + two left triangles).

    Args:
        size: Icon size in pixels (square)
        color: Icon color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the skip back icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 6
        bar_width = max(2, size // 8)
        triangle_width = (size - 2 * padding - bar_width) // 2
        pygame.draw.rect(surface, color, pygame.Rect(padding, padding, bar_width, size - 2 * padding))

        t1_left = padding + bar_width + 2
        t1_right = t1_left + triangle_width
        pygame.draw.polygon(surface, color, [(t1_right, padding), (t1_right, size - padding), (t1_left, size // 2)])

        t2_left = t1_right
        t2_right = t2_left + triangle_width
        pygame.draw.polygon(surface, color, [(t2_right, padding), (t2_right, size - padding), (t2_left, size // 2)])

    return _cached_icon("skip_back", size, color, bg_color, _draw)


def get_skip_forward_icon(
    size: int = 16, color: ColorRGB = (255, 255, 255), bg_color: ColorRGBA = (0, 0, 0, 0)
) -> pygame.Surface:
    """
    Generate a skip forward icon (two right triangles + vertical bar).

    Args:
        size: Icon size in pixels (square)
        color: Icon color as RGB tuple
        bg_color: Background color as RGBA tuple (transparent by default)

    Returns:
        pygame.Surface with the skip forward icon
    """

    def _draw(surface: pygame.Surface) -> None:
        padding = size // 6
        bar_width = max(2, size // 8)
        triangle_width = (size - 2 * padding - bar_width) // 2

        t1_left = padding
        t1_right = t1_left + triangle_width
        pygame.draw.polygon(surface, color, [(t1_left, padding), (t1_left, size - padding), (t1_right, size // 2)])

        t2_left = t1_right
        t2_right = t2_left + triangle_width
        pygame.draw.polygon(surface, color, [(t2_left, padding), (t2_left, size - padding), (t2_right, size // 2)])

        bar_x = size - padding - bar_width
        pygame.draw.rect(surface, color, pygame.Rect(bar_x, padding, bar_width, size - 2 * padding))

    return _cached_icon("skip_forward", size, color, bg_color, _draw)


def clear_icon_cache() -> None:
    """Clear the icon cache to free memory."""
    _icon_cache.clear()
