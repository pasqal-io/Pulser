# Copyright 2022 Pulser Development Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

from typing import cast

import numpy as np

from pulser.register._coordinates import COORD_PRECISION


def square_rect(rows: int, columns: int) -> np.ndarray:
    """A square lattice pattern in a rectangular shape.

    Args:
        rows: Number of rows.
        columns: Number of columns.

    Returns:
        The coordinates of the points in the pattern.
    """
    points = np.mgrid[:columns, :rows].transpose().reshape(-1, 2)
    # Centering
    points = points - np.ceil([columns / 2, rows / 2]) + 1
    return cast(np.ndarray, points)


def triangular_rect(rows: int, columns: int) -> np.ndarray:
    """A triangular lattice pattern in a rectangular shape.

    Args:
        rows: Number of rows.
        columns: Number of columns.

    Returns:
        The coordinates of the points in the pattern.
    """
    points = square_rect(rows, columns)
    points[:, 0] += 0.5 * np.mod(points[:, 1], 2)
    points[:, 1] *= np.sqrt(3) / 2
    return points


def triangular_hex(n_points: int) -> np.ndarray:
    """A triangular lattice pattern in an hexagonal shape.

    Args:
        n_points: The number of points in the pattern.


    Returns:
        The coordinates of the points in the pattern.
    """
    # y coordinates of the top vertex of a triangle
    crest_y = np.sqrt(3) / 2.0

    if n_points < 7:
        hex_coords = np.array(
            [
                (0.0, 0.0),
                (-0.5, crest_y),
                (0.5, crest_y),
                (1.0, 0.0),
                (0.5, -crest_y),
                (-0.5, -crest_y),
            ]
        )
        return hex_coords[:n_points]

    layers = int((-3.0 + np.sqrt(9 + 12 * (n_points - 1))) / 6.0)
    points_left = n_points - 1 - (layers**2 + layers) * 3

    # Coordinates of vertices
    start_x = [-1.0, -0.5, 0.5, 1.0, 0.5, -0.5]
    start_y = [0.0, crest_y, crest_y, 0, -crest_y, -crest_y]

    # Steps to place atoms, starting from a vertex
    delta_x = [0.5, 1.0, 0.5, -0.5, -1.0, -0.5]
    delta_y = [crest_y, 0.0, -crest_y, -crest_y, 0.0, crest_y]

    coords = np.array(
        [
            (
                start_x[side] * layer + atom * delta_x[side],
                start_y[side] * layer + atom * delta_y[side],
            )
            for layer in range(1, layers + 1)
            for side in range(6)
            for atom in range(1, layer + 1)
        ],
        dtype=float,
    )

    if points_left > 0:
        layer = layers + 1
        min_atoms_per_side = points_left // 6
        # Extra atoms after balancing all sides
        points_left %= 6

        # Order for placing left atoms
        # Top-Left, Top-Right, Bottom (C3 symmetry)...
        # ...Top, Bottom-Right, Bottom-Left (C6 symmetry)
        sides_order = [0, 3, 1, 4, 2, 5]

        coords2 = np.array(
            [
                (
                    start_x[side] * layer + atom * delta_x[side],
                    start_y[side] * layer + atom * delta_y[side],
                )
                for side in range(6)
                for atom in range(
                    1,
                    (
                        min_atoms_per_side + 2
                        if points_left > sides_order[side]
                        else min_atoms_per_side + 1
                    ),
                )
            ],
            dtype=float,
        )

        coords = np.concatenate((coords, coords2))

    coords = np.concatenate((np.zeros((1, 2)), coords))
    return coords


def _place_hexagons(centers: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Places a hexagon around each center, keeping shared corners only once.

    Args:
        centers: The coordinates of the centers of the hexagons.
        corners: The coordinates of the corners of a hexagon centered on the
            origin.

    Returns:
        The coordinates of the corners of all the hexagons, from bottom to top
        and from left to right.
    """
    points = (centers[:, np.newaxis] + corners).reshape(-1, 2)
    # The copies of a shared corner may differ by a numerical error, so they
    # have to be rounded before they are compared
    _, indices = np.unique(
        points[:, ::-1].round(COORD_PRECISION), axis=0, return_index=True
    )
    return cast(np.ndarray, points[indices])


def honeycomb_rect(hexagon_rows: int, hexagon_columns: int) -> np.ndarray:
    """A honeycomb lattice pattern in a rectangular shape.

    Args:
        hexagon_rows: Number of rows of hexagons.
        hexagon_columns: Number of hexagons in each row.

    Returns:
        The coordinates of the points in the pattern.
    """
    # The hexagons share their sides
    centers = triangular_rect(hexagon_rows, hexagon_columns) * np.sqrt(3)
    # Swapping x and y makes the hexagon point up
    corners = triangular_hex(7)[1:, ::-1]
    return _place_hexagons(centers, corners)


def kagome_rect(hexagon_rows: int, hexagon_columns: int) -> np.ndarray:
    """A kagome lattice pattern in a rectangular shape.

    Args:
        hexagon_rows: Number of rows of hexagons.
        hexagon_columns: Number of hexagons in each row.

    Returns:
        The coordinates of the points in the pattern.
    """
    # The hexagons share their corners
    centers = triangular_rect(hexagon_rows, hexagon_columns) * 2
    corners = triangular_hex(7)[1:]
    return _place_hexagons(centers, corners)


def ruby_rect(
    hexagon_rows: int, hexagon_columns: int, aspect_ratio: float
) -> np.ndarray:
    """A ruby lattice pattern in a rectangular shape.

    Args:
        hexagon_rows: Number of rows of hexagons.
        hexagon_columns: Number of hexagons in each row.
        aspect_ratio: Ratio between the long and the short sides of the
            rectangles.

    Returns:
        The coordinates of the points in the pattern.
    """
    # Each point of a honeycomb lattice becomes a triangle with sides of
    # length 1, which leaves a rectangle between neighbouring triangles
    centers = honeycomb_rect(hexagon_rows, hexagon_columns)
    # Distance between the centers of neighbouring triangles
    distance = aspect_ratio + 1 / np.sqrt(3)
    triangle = triangular_hex(3) - [0, 1 / np.sqrt(3)]  # Points down
    # Neighbouring triangles point in opposite directions: up if the height of
    # the center is 0.5 (plus a multiple of 1.5), and down if it is 1
    points_up = np.isclose(np.mod(centers[:, 1], 1.5), 0.5)
    triangles = np.where(
        points_up[:, np.newaxis, np.newaxis], -triangle, triangle
    )
    points = centers[:, np.newaxis] * distance + triangles
    return cast(np.ndarray, points.reshape(-1, 2))
