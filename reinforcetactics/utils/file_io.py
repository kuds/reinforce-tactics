"""
File I/O utilities for maps, saves, and replays.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reinforcetactics.experiments.artifacts import write_json_atomic
from reinforcetactics.rules import MIN_MAP_SIZE, MIN_STRIP_SIZE

logger = logging.getLogger(__name__)


class FileIO:
    """Handles all file I/O operations for the game."""

    @staticmethod
    def read_map(filepath):
        """
        Load a map from a CSV file to start a game on (``core.setup``).

        Unlike ``load_map`` it raises instead of returning None, and it
        refuses a grid with missing cells, which ``load_map`` quietly fills
        with grass. For a well-formed file both return the same grid.

        Args:
            filepath: Path to the CSV map file

        Returns:
            pandas DataFrame containing the map data

        Raises:
            FileNotFoundError: If there is no such file
            ValueError: If the file is not a rectangular grid of tile codes
        """
        try:
            map_data = pd.read_csv(filepath, header=None, dtype=str, skipinitialspace=True)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError(f"Map file {filepath} is not a rectangular grid of tile codes: {exc}") from exc
        missing = np.argwhere(map_data.isna().to_numpy())
        if len(missing):
            row, column = (int(i) + 1 for i in missing[0])
            raise ValueError(
                f"Map file {filepath} is not a rectangular grid of tile codes: row {row} has no tile code in column {column}"
            )
        return map_data.map(lambda cell: str(cell).strip())

    @staticmethod
    def load_map(filepath):
        """
        Load a map from a CSV file, in map coordinates (no display padding).

        Games, saves and replays are all played on this grid; a caller that
        frames the map for the screen pads it itself (``pad_for_display``).

        Args:
            filepath: Path to the CSV map file

        Returns:
            pandas DataFrame containing the map data, or None if the file
            is missing or cannot be read
        """
        try:
            # Load CSV file - force all data to be strings and strip whitespace
            map_data = pd.read_csv(
                filepath,
                header=None,
                dtype=str,  # Force everything to be strings
                skipinitialspace=True,  # Skip whitespace after delimiter
            )

            # Strip whitespace from all cells and drop empty rows/columns
            map_data = map_data.map(lambda x: str(x).strip() if pd.notna(x) else "p")

            # Drop rows that are all 'p' (likely empty rows)
            # But keep at least some content
            map_data = map_data.replace("nan", "o")  # Replace any 'nan' strings with grass

            # Remove completely empty rows and columns
            map_data = map_data.dropna(axis=0, how="all")  # Drop empty rows
            map_data = map_data.dropna(axis=1, how="all")  # Drop empty columns

            # Reset index after dropping
            return map_data.reset_index(drop=True)

        except FileNotFoundError:
            print(f"❌ Map file not found: {filepath}")
            return None
        except Exception as e:
            print(f"❌ Error loading map: {e}")
            import traceback

            traceback.print_exc()
            return None

    @staticmethod
    def pad_for_display(map_data, min_size=MIN_MAP_SIZE, border_size=2):
        """
        Frame a map for on-screen display: centre it in at least
        ``min_size`` x ``min_size`` ocean, then add ``border_size`` rings of
        ocean around that.

        Used by the map editor, replay viewer and video export.

        Args:
            map_data: pandas DataFrame, numpy array or list of rows
            min_size: Minimum width and height before the border (0 = none)
            border_size: Number of ocean border layers

        Returns:
            tuple: (padded DataFrame, offset_x, offset_y), where the offsets
            are where the map's (0, 0) lands, border included
        """
        if not isinstance(map_data, pd.DataFrame):
            map_data = pd.DataFrame(map_data)
        padded, offset_x, offset_y = FileIO._pad_map(map_data, min_size, min_size)
        padded = FileIO.add_water_border(padded, border_size)
        border = max(border_size, 0)
        return padded, offset_x + border, offset_y + border

    @staticmethod
    def _pad_map(map_data, min_width, min_height):
        """
        Pad a map to minimum dimensions with ocean tiles.

        A dimension already at or above its minimum is kept as is.

        Args:
            map_data: pandas DataFrame with map data
            min_width: Minimum width
            min_height: Minimum height

        Returns:
            tuple: (padded_map, offset_x, offset_y) where offsets are the padding on left/top
        """
        current_height, current_width = map_data.shape

        # Calculate padding needed
        pad_width = max(0, min_width - current_width)
        pad_height = max(0, min_height - current_height)

        if pad_width > 0 or pad_height > 0:
            # Pad with ocean tiles ('o')
            padded = pd.DataFrame(np.full((current_height + pad_height, current_width + pad_width), "o", dtype=object))

            # Copy original data into center
            start_y = pad_height // 2
            start_x = pad_width // 2
            end_y = start_y + current_height
            end_x = start_x + current_width
            padded.iloc[start_y:end_y, start_x:end_x] = map_data.values

            return padded, start_x, start_y

        return map_data, 0, 0

    @staticmethod
    def strip_water_border(map_data, min_size=MIN_STRIP_SIZE):
        """
        Strip ocean borders from a map by removing full-ocean rows/columns
        from each side independently until a non-ocean row/column is found
        or minimum size is reached.

        This handles off-center maps by stripping each side based on how many
        consecutive ocean rows/columns exist on that side, rather than requiring
        all four sides to have ocean borders before stripping.

        Args:
            map_data: pandas DataFrame with map data
            min_size: Minimum map size to preserve (default: MIN_STRIP_SIZE)

        Returns:
            pandas DataFrame with ocean borders stripped
        """
        if map_data is None or map_data.empty:
            return map_data

        result = map_data.copy()
        height, width = result.shape

        # Count consecutive ocean rows from top
        top_strip = 0
        for i in range(height):
            if all(tile == "o" for tile in result.iloc[i, :].values):
                top_strip += 1
            else:
                break

        # Count consecutive ocean rows from bottom
        bottom_strip = 0
        for i in range(height - 1, -1, -1):
            if all(tile == "o" for tile in result.iloc[i, :].values):
                bottom_strip += 1
            else:
                break

        # Count consecutive ocean columns from left
        left_strip = 0
        for j in range(width):
            if all(tile == "o" for tile in result.iloc[:, j].values):
                left_strip += 1
            else:
                break

        # Count consecutive ocean columns from right
        right_strip = 0
        for j in range(width - 1, -1, -1):
            if all(tile == "o" for tile in result.iloc[:, j].values):
                right_strip += 1
            else:
                break

        # Calculate how much we can actually strip while respecting min_size
        max_vertical_strip = max(0, height - min_size)
        max_horizontal_strip = max(0, width - min_size)

        # Limit strips to respect minimum size
        total_vertical = top_strip + bottom_strip
        total_horizontal = left_strip + right_strip

        if total_vertical > max_vertical_strip:
            # Scale down proportionally if we would go below min_size
            if total_vertical > 0:
                scale = max_vertical_strip / total_vertical
                # Use round() to minimize leftover ocean borders
                top_strip = round(top_strip * scale)
                bottom_strip = round(bottom_strip * scale)
                # Ensure we don't exceed max by adjusting the larger value
                while top_strip + bottom_strip > max_vertical_strip:
                    if top_strip >= bottom_strip:
                        top_strip -= 1
                    else:
                        bottom_strip -= 1

        if total_horizontal > max_horizontal_strip:
            # Scale down proportionally if we would go below min_size
            if total_horizontal > 0:
                scale = max_horizontal_strip / total_horizontal
                # Use round() to minimize leftover ocean borders
                left_strip = round(left_strip * scale)
                right_strip = round(right_strip * scale)
                # Ensure we don't exceed max by adjusting the larger value
                while left_strip + right_strip > max_horizontal_strip:
                    if left_strip >= right_strip:
                        left_strip -= 1
                    else:
                        right_strip -= 1

        # Apply the strips
        if top_strip > 0 or bottom_strip > 0 or left_strip > 0 or right_strip > 0:
            row_end = height - bottom_strip if bottom_strip > 0 else height
            col_end = width - right_strip if right_strip > 0 else width
            result = result.iloc[top_strip:row_end, left_strip:col_end]
            result = result.reset_index(drop=True)
            result.columns = range(result.shape[1])

        return result

    @staticmethod
    def add_water_border(map_data, border_size=2):
        """
        Add ocean borders around a map for UI display.

        Args:
            map_data: pandas DataFrame with map data
            border_size: Number of ocean border layers to add (default: 2)

        Returns:
            pandas DataFrame with ocean borders added
        """
        if map_data is None or map_data.empty or border_size <= 0:
            return map_data

        height, width = map_data.shape
        new_height = height + 2 * border_size
        new_width = width + 2 * border_size

        # Create new map filled with ocean
        bordered = pd.DataFrame(np.full((new_height, new_width), "o", dtype=object))

        # Copy original data into center
        bordered.iloc[border_size : border_size + height, border_size : border_size + width] = map_data.values

        return bordered

    @staticmethod
    def generate_random_map(width, height, num_players=2, *, seed: int | None = None):
        """
        Generate a random map.

        Args:
            width: Map width
            height: Map height
            num_players: Number of players (2-4)
            seed: Optional local terrain-generation seed. The default uses the global NumPy RNG.

        Returns:
            pandas DataFrame containing the generated map
        """
        randint = np.random.randint if seed is None else np.random.default_rng(seed).integers

        # Ensure minimum size
        width = max(width, MIN_MAP_SIZE)
        height = max(height, MIN_MAP_SIZE)

        # Create base map with grass
        map_data = np.full((height, width), "p", dtype=object)

        # Add some variety - forests, mountains, water
        num_tiles = width * height

        # Add forests (10% of tiles)
        for _ in range(num_tiles // 10):
            x, y = randint(0, width), randint(0, height)
            map_data[y, x] = "f"

        # Add mountains (5% of tiles)
        for _ in range(num_tiles // 20):
            x, y = randint(0, width), randint(0, height)
            map_data[y, x] = "m"

        # Add water (3% of tiles)
        for _ in range(num_tiles // 33):
            x, y = randint(0, width), randint(0, height)
            map_data[y, x] = "w"

        # Place headquarters for each player in corners
        if num_players >= 1:
            map_data[1, 1] = "h_1"  # Player 1 HQ (top-left)
            map_data[1, 2] = "b_1"  # Player 1 Building
            map_data[2, 1] = "b_1"  # Player 1 Building

        if num_players >= 2:
            map_data[height - 2, width - 2] = "h_2"  # Player 2 HQ (bottom-right)
            map_data[height - 2, width - 3] = "b_2"  # Player 2 Building
            map_data[height - 3, width - 2] = "b_2"  # Player 2 Building

        if num_players >= 3:
            map_data[1, width - 2] = "h_3"  # Player 3 HQ (top-right)
            map_data[1, width - 3] = "b_3"
            map_data[2, width - 2] = "b_3"

        if num_players >= 4:
            map_data[height - 2, 1] = "h_4"  # Player 4 HQ (bottom-left)
            map_data[height - 2, 2] = "b_4"
            map_data[height - 3, 1] = "b_4"

        # Add some neutral towers in the center area
        center_x, center_y = width // 2, height // 2
        for dx, dy in [(0, 0), (3, 0), (0, 3), (3, 3)]:
            x, y = center_x + dx - 2, center_y + dy - 2
            if 0 <= x < width and 0 <= y < height:
                if map_data[y, x] == "p":  # Only place on grass
                    map_data[y, x] = "t"

        return pd.DataFrame(map_data)

    @staticmethod
    def save_game(game_state, filepath=None):
        """
        Save a game state to a JSON file.

        The file is replaced in one step, so an interrupted save leaves the
        previous file (or none), never half of one.

        Args:
            game_state: GameState instance to save
            filepath: Path to save file (auto-generated under ``saves/`` if None)

        Returns:
            Path to the saved file

        Raises:
            OSError: If the file cannot be written.
        """
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = Path("saves") / f"save_{timestamp}.json"

        write_json_atomic(filepath, game_state.to_dict())
        logger.info("Game saved: %s", filepath)
        return str(filepath)

    @staticmethod
    def save_replay(action_history, game_info, filepath=None):
        """
        Save a replay to a JSON file.

        The file is replaced in one step, so an interrupted save leaves the
        previous file (or none), never half of one.

        Args:
            action_history: List of actions taken during the game
            game_info: Dictionary with game metadata (see
                ``serialization.build_replay_game_info``)
            filepath: Path to save file (auto-generated under ``replays/`` if None)

        Returns:
            Path to the saved replay file

        Raises:
            OSError: If the file cannot be written.
        """
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = Path("replays") / f"replay_{timestamp}.json"

        replay_data = {"timestamp": datetime.now().isoformat(), "game_info": game_info, "actions": action_history}
        write_json_atomic(filepath, replay_data)
        logger.info("Replay saved: %s", filepath)
        return str(filepath)

    @staticmethod
    def load_replay(filepath):
        """
        Load a replay from a JSON file.

        Args:
            filepath: Path to the replay file

        Returns:
            Dictionary with replay data
        """
        try:
            with open(filepath, encoding="utf-8") as f:
                replay_data = json.load(f)

            print(f"✅ Replay loaded: {filepath}")
            return replay_data

        except FileNotFoundError:
            print(f"❌ Replay file not found: {filepath}")
            return None
        except Exception as e:
            print(f"❌ Error loading replay: {e}")
            return None

    @staticmethod
    def load_replay_map(game_info):
        """
        Build the terrain a replay was played on.

        Uses the ``initial_map`` the replay recorded (every GameState replay
        records one, random-map games included). Replays without it, such as
        tournament replays whose map could not be inlined, fall back to the
        recorded ``map_file``, loaded unpadded as the tournament runner
        records it. There is deliberately no random-map fallback: replaying
        the actions on freshly generated terrain shows a different game.

        Args:
            game_info: The replay's ``game_info`` dict

        Returns:
            pandas DataFrame with the starting map

        Raises:
            ValueError: If the replay records neither usable terrain nor a
                loadable map file.
        """
        initial_map = game_info.get("initial_map")
        if initial_map:
            return pd.DataFrame(initial_map)

        map_file = game_info.get("map_file")
        if map_file:
            map_data = FileIO.load_map(map_file)
            if map_data is not None:
                return map_data
            raise ValueError(f"Replay has no recorded map and its map file could not be loaded: {map_file}")

        raise ValueError("Replay has no recorded map ('initial_map') and no map file to rebuild it from")

    @staticmethod
    def save_map(map_data, filepath):
        """
        Save a map to a CSV file.

        Ocean borders are automatically stripped before saving to reduce file size.

        Args:
            map_data: pandas DataFrame with map data
            filepath: Path to save the map

        Returns:
            Path to the saved file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Strip ocean borders before saving
            stripped_map = FileIO.strip_water_border(map_data)

            stripped_map.to_csv(filepath, header=False, index=False)
            print(f"✅ Map saved: {filepath}")
            return str(filepath)

        except Exception as e:
            print(f"❌ Error saving map: {e}")
            return None
