# Copyright 2024 Pulser Development Team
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

from typing import Literal

import numpy as np
from scipy.spatial import Delaunay, cKDTree

import pulser.math as pm
import pulser.register._patterns as patterns


def _candidates_between_atoms(
    atom_coords: np.ndarray, atom_tree: cKDTree, min_trap_dist: float
) -> np.ndarray:
    """Midpoints of nearby atom pairs and circumcentres of atom triangles.

    These are the points furthest from the surrounding atoms, i.e. the
    best spots for traps placed in between atoms. A regular mesh often
    misses them because the space available there is very small.

    Midpoints are limited to pairs closer than 4 * min_trap_dist: the mesh
    covers gaps wider than 2 * min_trap_dist + sqrt(2) * mesh_resolution,
    so this leaves a margin while avoiding all O(n_atoms**2) pairs. The
    triangle circumcentres capture any remaining useful candidates.
    """
    # Midpoints of close pairs
    close_pairs = atom_tree.query_pairs(
        r=4 * min_trap_dist, output_type="ndarray"
    )
    candidates = [atom_coords[close_pairs].mean(axis=1)]
    try:
        # Each Delaunay triangle joins three neighbouring atoms and its
        # circumcircle contains no other atom, so its circumcentre is the
        # centre of an empty gap between those neighbours.
        triangles = atom_coords[Delaunay(atom_coords).simplices]
    except (RuntimeError, ValueError):
        pass  # Fewer than 3 atoms, or all atoms are collinear
    else:
        # Circumcentres of non-obtuse Delaunay triangles.
        candidates.append(_acute_circumcentres(triangles))
    return np.concatenate(candidates)


def _acute_circumcentres(triangles: np.ndarray) -> np.ndarray:
    """Circumcentres of the non-obtuse triangles.

    The circumcentre is equidistant from the three corners, so it is the
    point of the triangle furthest from them. In an obtuse triangle it
    lies outside and is skipped; the edge midpoints cover that case.

    Args:
        triangles: The corners of each triangle, shape (n_triangles, 3, 2).

    Returns:
        The circumcentres, shape (n_non_obtuse_triangles, 2).
    """
    # Corners (A, B, C) shifted to (B, C, A) and (C, A, B)
    next_corners = np.roll(triangles, -1, axis=1)
    prev_corners = np.roll(triangles, 1, axis=1)
    # Edge vectors opposite each corner: B - C, C - A, A - B
    opposite_edges = next_corners - prev_corners
    # Their squared lengths a², b², c², shape (n_triangles, 3)
    sq_edge_lengths = np.sum(opposite_edges**2, axis=2)
    # a² + b² + c² per triangle, shape (n_triangles, 1) to broadcast
    sum_sq_edge_lengths = sq_edge_lengths.sum(axis=1, keepdims=True)
    # Unnormalised barycentric weights of the circumcentre:
    # a²(b² + c² - a²), b²(c² + a² - b²), c²(a² + b² - c²), see
    # https://en.wikipedia.org/wiki/Circumcircle#Barycentric_coordinates
    weights = sq_edge_lengths * (sum_sq_edge_lengths - 2 * sq_edge_lengths)
    # A negative weight means an angle > 90°, i.e. circumcentre outside
    is_non_obtuse = np.all(weights >= 0, axis=1)
    weights = weights[is_non_obtuse]
    corners = triangles[is_non_obtuse]
    # Scale each triangle's weights to sum to 1
    weights /= weights.sum(axis=1, keepdims=True)
    # w_A·A + w_B·B + w_C·C per triangle: (k, 1, 3) @ (k, 3, 2) -> (k, 2)
    circumcentres: np.ndarray = (weights[:, None, :] @ corners)[:, 0]
    return circumcentres


def generate_trap_coordinates(
    atom_coords: np.ndarray,
    min_trap_dist: float,
    max_radial_dist: int,
    max_layout_filling: float,
    optimal_layout_filling: float | None = None,
    mesh_resolution: float = 1.0,
    min_traps: int = 1,
    max_traps: int | None = None,
    center_weight: float = 0.1,
    balance_weight: float = 0.5,
    mesh: Literal["triangular", "square"] = "triangular",
) -> list[np.ndarray]:
    """Generates trap coordinates for a collection of atom coordinates.

    The candidate trap positions are restricted to a disk of radius
    `max_radial_dist` and consist of:
        - a triangular or square mesh of resolution `mesh_resolution`, with
          horizontal rows like in `Register.triangular_lattice()`,
        - the closest sites to each atom in a lattice of the same type and
          orientation as the mesh but of spacing `min_trap_dist` (6 sites
          for a triangular lattice, 8 for a square one),
        - the midpoints and triangle circumcentres of the atoms (so that traps
          can be placed in between atoms).

    Candidates closer than `min_trap_dist` to any atom or trap are
    discarded and traps are iteratively selected from the remaining ones
    until the ratio of atoms to traps is at most max_layout_filling and as
    close as possible to optimal_layout_filling, while being above min_traps
    and below max_traps.

    Each trap is the candidate with the lowest score, which is the sum of:
        - the distance to its nearest atom (favoring traps as close as
          possible to an atom, including isolated ones),
        - center_weight * distance to the origin (favoring central traps),
        - balance_weight * min_trap_dist * reservoir traps already placed
          next to its nearest atom (spreading traps across all atoms).

    Args:
        atom_coords: The coordinates where atoms will be placed.
        min_trap_dist: The minimum distance between traps, in µm.
        max_radial_dist: The maximum distance from the origin, in µm.
        max_layout_filling: The maximum ratio of atoms to traps.
        optimal_layout_filling: An optional value for the optimal ratio of
            atoms to traps. If not given, takes max_layout_filling.
        mesh_resolution: The spacing between points in the mesh of candidate
            coordinates, in µm.
        min_traps: The minimum number of traps in the resulting layout.
        max_traps: The maximum number of traps in the resulting layout.
        center_weight: Penalty per µm of distance from the origin, relative
            to the atom distances.
        balance_weight: Penalty (in units of min_trap_dist) for each
            reservoir trap already placed next to the same atom.
        mesh: The type of lattice used for the candidate coordinates.
    """
    optimal_layout_filling = optimal_layout_filling or max_layout_filling
    assert optimal_layout_filling <= max_layout_filling
    assert max_traps is None or min_traps <= max_traps

    # Mesh centred on the origin, large enough to cover the disk, and the
    # closest sites around an atom in a lattice of the same type
    n_cols = int(max_radial_dist / mesh_resolution) + 1
    if mesh == "triangular":
        n_rows = int(max_radial_dist / (mesh_resolution * np.sqrt(3) / 2)) + 1
        mesh_coords = patterns.triangular_rect(2 * n_rows + 1, 2 * n_cols + 1)
        closest_sites = patterns.triangular_hex(7)
    else:
        mesh_coords = patterns.square_rect(2 * n_cols + 1, 2 * n_cols + 1)
        closest_sites = patterns.square_rect(3, 3)
    mesh_coords = mesh_resolution * mesh_coords
    # Includes the atom itself, which is discarded with the other candidates
    # that are too close to an atom
    closest_sites = min_trap_dist * closest_sites

    n_atoms = len(atom_coords)

    # Accounts for the case when the needed number is less than min_traps
    min_traps = max(
        np.ceil(n_atoms / max_layout_filling).astype(int), min_traps
    )

    # Use max() in case min_traps is larger than the optimal number
    target_traps = max(
        np.round(n_atoms / optimal_layout_filling).astype(int),
        min_traps,
    )
    if max_traps:
        target_traps = min(target_traps, max_traps)

    atom_tree = cKDTree(atom_coords)  # not a copy, so don't modify atom_coords
    # Add the spots next to and in between atoms that the mesh can miss
    candidates = np.concatenate(
        [
            mesh_coords,
            (atom_coords[:, None] + closest_sites).reshape(-1, 2),
            _candidates_between_atoms(atom_coords, atom_tree, min_trap_dist),
        ]
    )
    dist_to_origin = np.linalg.norm(candidates, axis=1)
    in_circle = dist_to_origin <= max_radial_dist
    candidates = candidates[in_circle]
    dist_to_origin = dist_to_origin[in_circle]

    # Each new trap is the free candidate with the lowest score:
    #   distance to its nearest atom
    #   + center_weight * distance to the origin
    #   + balance_weight * min_trap_dist * reservoir traps already placed
    #     next to its nearest atom
    # Only the last term changes as traps are placed.

    # A KD-tree query keeps memory linear in the number of candidates.
    nearest_dists, nearest_atoms = atom_tree.query(candidates)
    # Candidates too close to an atom can never hold a trap: drop them
    min_dist = min_trap_dist - pm.VALIDATION_TOLERANCE
    valid_candidates = nearest_dists >= min_dist
    candidates = candidates[valid_candidates]
    # The part of the score that does not change as traps are placed
    static_score = (
        nearest_dists[valid_candidates]
        + center_weight * dist_to_origin[valid_candidates]
    )
    # Each candidate is assigned to its nearest atom, for the balancing term
    assigned_atom = nearest_atoms[valid_candidates]
    # A candidate is free while it is also far enough from every trap
    is_free = np.ones(len(candidates), dtype=bool)
    # Number of reservoir traps assigned to each atom so far
    reservoir_traps_per_atom = np.zeros(n_atoms)
    penalty_per_trap = balance_weight * min_trap_dist

    # The layout starts with one trap under each atom
    traps = list(atom_coords)
    for _ in range(target_traps - n_atoms):
        # Indices of the candidates still free
        free = np.flatnonzero(is_free)
        if free.size == 0:
            break
        score = (
            static_score[free]
            + penalty_per_trap * reservoir_traps_per_atom[assigned_atom[free]]
        )
        best = free[np.argmin(score)]
        traps.append(candidates[best])
        # Candidates of the same atom now score worse, spreading the traps
        reservoir_traps_per_atom[assigned_atom[best]] += 1
        # Candidates too close to the new trap are no longer free
        is_free &= (
            np.linalg.norm(candidates - candidates[best], axis=1) >= min_dist
        )
    if len(traps) < min_traps:
        raise RuntimeError(
            f"Failed to find a site for {min_traps - len(traps)} traps."
        )
    return traps
