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

import numpy as np
from scipy.spatial import Delaunay, cKDTree

import pulser.math as pm

# Penalty per µm of distance from the origin, relative to atom distances
_CENTER_WEIGHT = 0.1
# Penalty (in units of min_trap_dist) for each reservoir trap already
# placed next to the same atom, to spread traps across all atoms
_BALANCE_WEIGHT = 0.5


def _candidates_between_atoms(
    atom_coords: np.ndarray, min_trap_dist: float
) -> np.ndarray:
    """Midpoints of nearby atom pairs and circumcentres of atom triangles.

    These are the points furthest from the surrounding atoms, i.e. the
    best spots for traps placed in between atoms. A regular mesh often
    misses them because the space available there is very small.
    """
    # Pairs further apart than 4 * min_trap_dist are skipped: there would
    # be O(n_atoms**2) of them, and the triangle circumcentres below
    # already cover the wide gaps they span
    close_pairs = cKDTree(atom_coords).query_pairs(
        r=4 * min_trap_dist, output_type="ndarray"
    )
    candidates = [atom_coords[close_pairs].mean(axis=1)]
    try:
        # Delaunay triangles have atoms as corners and contain no other
        # atom, so they tile the gaps between neighbours
        triangles = atom_coords[Delaunay(atom_coords).simplices]
    except (RuntimeError, ValueError):
        pass  # Fewer than 3 atoms, or all atoms are collinear
    else:
        candidates.append(_acute_circumcentres(triangles))
    return np.concatenate(candidates)


def _acute_circumcentres(triangles: np.ndarray) -> np.ndarray:
    """Circumcentres of the non-obtuse triangles, shape (n_triangles, 3, 2).

    The circumcentre is equidistant from the three corners, so it is the
    point of the triangle furthest from them. In an obtuse triangle it
    lies outside, and the best spot is instead the midpoint of the longest
    edge, which is already a candidate.
    """
    # Squared length of the edge opposite each corner
    sq_edges = np.sum(
        (np.roll(triangles, -1, axis=1) - np.roll(triangles, 1, axis=1)) ** 2,
        axis=2,
    )
    # Barycentric weights of the circumcentre: a²(b² + c² - a²), etc.
    # They are all non-negative iff the triangle is not obtuse
    weights = sq_edges * (sq_edges.sum(axis=1, keepdims=True) - 2 * sq_edges)
    non_obtuse = np.all(weights >= 0, axis=1)
    weights = weights[non_obtuse]
    weights /= weights.sum(axis=1, keepdims=True)
    # Weighted sum of the corners, one triangle at a time
    centres: np.ndarray = (weights[:, None, :] @ triangles[non_obtuse])[:, 0]
    return centres


def generate_trap_coordinates(
    atom_coords: np.ndarray,
    min_trap_dist: float,
    max_radial_dist: int,
    max_layout_filling: float,
    optimal_layout_filling: float | None = None,
    mesh_resolution: float = 1.0,
    min_traps: int = 1,
    max_traps: int | None = None,
) -> list[np.ndarray]:
    """Generates trap coordinates for a collection of atom coordinates.

    The candidate trap positions are a mesh of resolution `mesh_resolution`
    covering a disk of radius `max_radial_dist`, plus the midpoints and
    triangle circumcentres of the atoms (so that traps can be placed in between
    atoms). Candidates closer than `min_trap_dist` to any atom or trap are
    discarded and traps are iteratively selected from the remaining ones
    until the ratio of atoms to traps is at most max_layout_filling and as
    close as possible to optimal_layout_filling, while being above min_traps
    and below max_traps.

    Each trap is the candidate with the lowest score, a weighted sum of:
        - the mean distance to its nearest atoms (favoring traps in between
          atoms),
        - the number of traps already placed next to the same atom (spreading
          traps across all atoms),
        - the distance to the origin.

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
    """
    optimal_layout_filling = optimal_layout_filling or max_layout_filling
    assert optimal_layout_filling <= max_layout_filling
    assert max_traps is None or min_traps <= max_traps

    # Candidate trap positions: a square mesh (cropped to the disk below)
    # plus the spots in between atoms that the mesh can miss
    side = np.linspace(
        -max_radial_dist,
        max_radial_dist,
        num=int(2 * max_radial_dist / mesh_resolution),
    )
    mesh_x, mesh_y = np.meshgrid(side, side)
    candidates = np.concatenate(
        [
            np.c_[mesh_x.ravel(), mesh_y.ravel()],
            _candidates_between_atoms(atom_coords, min_trap_dist),
        ]
    )
    dist_to_origin = np.linalg.norm(candidates, axis=1)
    in_disk = dist_to_origin <= max_radial_dist + pm.VALIDATION_TOLERANCE
    candidates, dist_to_origin = candidates[in_disk], dist_to_origin[in_disk]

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

    # Each new trap is the free candidate with the lowest score:
    #   mean distance to its 2 nearest atoms (low in the gaps between atoms)
    #   + _CENTER_WEIGHT * distance to the origin
    #   + _BALANCE_WEIGHT * min_trap_dist * reservoir traps already placed
    #     next to its nearest atom
    # Only the last term changes as traps are placed.
    # A KD-tree query keeps memory linear in the number of candidates, where
    # a full (candidates x atoms) distance matrix would not.
    n_nearest = min(2, n_atoms)
    nearest_dists, nearest_atoms = cKDTree(atom_coords).query(
        candidates, k=list(range(1, n_nearest + 1))
    )
    static_score = nearest_dists.mean(axis=1) + _CENTER_WEIGHT * dist_to_origin
    closest_atom = nearest_atoms[:, 0]
    reservoir_traps_per_atom = np.zeros(n_atoms)
    penalty_per_trap = _BALANCE_WEIGHT * min_trap_dist

    # A candidate is free while it is far enough from every atom and trap
    min_dist = min_trap_dist - pm.VALIDATION_TOLERANCE
    is_free = nearest_dists[:, 0] >= min_dist
    traps = list(atom_coords)
    for _ in range(target_traps - n_atoms):
        free = np.flatnonzero(is_free)
        if free.size == 0:
            break
        score = (
            static_score[free]
            + penalty_per_trap * reservoir_traps_per_atom[closest_atom[free]]
        )
        best = free[np.argmin(score)]
        traps.append(candidates[best])
        reservoir_traps_per_atom[closest_atom[best]] += 1
        is_free &= (
            np.linalg.norm(candidates - candidates[best], axis=1) >= min_dist
        )
    if len(traps) < min_traps:
        raise RuntimeError(
            f"Failed to find a site for {min_traps - len(traps)} traps."
        )
    return traps
