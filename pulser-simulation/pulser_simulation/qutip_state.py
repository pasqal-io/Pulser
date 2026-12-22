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
"""Definition of QutipState."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Type, TypeVar

import numpy as np
import qutip

from pulser.backend.state import Eigenstate, State
from pulser.math.multinomial import multinomial

QutipStateType = TypeVar("QutipStateType", bound="QutipState")

QuditOp = Mapping[str, complex]
TensorOp = Sequence[tuple[QuditOp, Collection[int]]]
FullOp = Sequence[tuple[complex, TensorOp]]


class QutipState(State[complex, float]):
    """A quantum state stored as a qutip.Qobj.

    Args:
        state: The state as a qutip.Qobj. Can be a statevector
            or a density matrix.
        eigenstates: The eigenstates that form a qudit's eigenbasis, each
            given as an individual character. The order of the eigenstates
            matters, as for eigenstates ("a", "b", ...),  "a" will be
            associated to eigenvector (1, 0, ...), "b" to (0, 1, ...) and
            so on.
    """

    def __init__(
        self, state: qutip.Qobj, *, eigenstates: Sequence[Eigenstate]
    ):
        """Initializes a QutipState."""
        super().__init__(eigenstates=eigenstates)
        valid_types = ("ket", "bra", "oper")
        if not isinstance(state, qutip.Qobj) or state.type not in valid_types:
            raise TypeError(
                "'state' must be a qutip.Qobj with one of types "
                f"{valid_types}, not {state!r}."
            )
        self._state = state.dag() if state.isbra else state
        self._validate_shape(self._state.shape, self.qudit_dim)

    @property
    def n_qudits(self) -> int:
        """The number of qudits in the state."""
        return round(math.log(self._state.shape[0], self.qudit_dim))

    def to_qobj(self) -> qutip.Qobj:
        """Returns a copy of the state's Qobj representation."""
        return self._state.copy()

    def to_oper(self: QutipStateType) -> QutipStateType:
        """Returns the state as a density matrix.

        A state vector ``|a>`` is converted to the density matrix ``|a><a|``,
        while a density matrix is returned as is.
        """
        if self._state.isoper:
            return self
        return type(self)(self._state.proj(), eigenstates=self.eigenstates)

    def overlap(self, other: QutipState) -> float:
        """Compute the overlap between this state and another of the same type.

        Generally computes ``Tr[AB]`` for mixed states ``A`` and ``B``, which
        corresponds to ``|<a|b>|^2`` for pure states
        ``A=|a><a|`` and ``B=|b><b|``.

        Args:
            other: The other state.

        Returns:
            The overlap between the two states.
        """
        if not isinstance(other, QutipState):
            raise TypeError(
                "'QutipState.overlap()' expects another 'QutipState', not "
                f"{type(other)}. Got {other!r}."
            )
        if (
            self.n_qudits != other.n_qudits
            or self.qudit_dim != other.qudit_dim
        ):
            raise ValueError(
                "Can't calculate the overlap between a state with "
                f"{self.n_qudits} {self.qudit_dim}-dimensional qudits and "
                f"another with {other.n_qudits} {other.qudit_dim}-dimensional "
                "qudits."
            )
        if self.eigenstates != other.eigenstates:
            msg = (
                "Can't calculate the overlap between states with eigenstates "
                f"{self.eigenstates} and {other.eigenstates}."
            )
            if set(self.eigenstates) != set(other.eigenstates):
                raise ValueError(msg)
            raise NotImplementedError(msg)
        overlap = self._state.overlap(other._state)
        if self._state.isket and other._state.isket:
            overlap = np.abs(overlap) ** 2
        return float(overlap.real)

    def _basis_state_probabilities(self) -> np.ndarray:
        """The unnormalized probability of each basis state, by index."""
        probs: np.ndarray
        if not self._state.isket:
            probs = np.abs(self._state.diag()).real
        else:
            probs = (np.abs(self._state.full()) ** 2).flatten().real
        return probs

    def probabilities(self, *, cutoff: float = 1e-12) -> dict[str, float]:
        """Extracts the probabilties of measuring each basis state combination.

        The probabilities are normalized to sum to 1.

        Args:
            cutoff: The value below which a probability is considered to be
                zero.

        Returns:
            A mapping between basis state combinations and their respective
            probabilities.
        """
        probs = self._basis_state_probabilities()
        non_zero = np.argwhere(probs > cutoff).flatten()
        # Renormalize to make the non-zero probablilites sum to 1.
        probs = probs[non_zero]
        probs = probs / np.sum(probs)
        return dict(
            zip(
                map(
                    self.get_basis_state_from_index,  # type: ignore[arg-type]
                    non_zero,
                ),
                probs,
            )
        )

    def bitstring_probabilities(
        self, *, one_state: Eigenstate | None = None, cutoff: float = 1e-12
    ) -> Mapping[str, float]:
        """Extracts the probabilties of measuring each bitstring.

        Args:
            one_state: The eigenstate that measures to 1. Can be left undefined
                if the state's eigenstates form a known eigenbasis with a
                defined "one state".
            cutoff: The value below which a probability is considered to be
                zero.

        Returns:
            A mapping between bitstrings and their respective probabilities.
        """
        one_state = one_state or self.infer_one_state()
        zero_states = set(self.eigenstates) - {one_state}
        probs = self.probabilities(cutoff=cutoff)
        bitstring_probs: dict[str, float] = defaultdict(float)
        for state_str in probs:
            bitstring = state_str.replace(one_state, "1")
            for s_ in zero_states:
                bitstring = bitstring.replace(s_, "0")
            bitstring_probs[bitstring] += probs[state_str]
        return dict(bitstring_probs)

    def sample(
        self,
        *,
        num_shots: int,
        one_state: Eigenstate | None = None,
        p_false_pos: float = 0.0,
        p_false_neg: float = 0.0,
    ) -> Counter[str]:
        """Sample bitstrings from the state, taking into account error rates.

        Args:
            num_shots: How many bitstrings to sample.
            one_state: The eigenstate that measures to 1. Can be left undefined
                if the state's eigenstates form a known eigenbasis with a
                defined "one state".
            p_false_pos: The rate at which a 0 is read as a 1.
            p_false_neg: The rate at which a 1 is read as a 0.

        Returns:
            The measured bitstrings, by count.
        """
        one_state = one_state or self.infer_one_state()
        probs = self._basis_state_probabilities()
        # Sample basis state indices directly, so that only the sampled
        # states (instead of the full Hilbert space) are turned into strings
        indices = multinomial(num_shots, probs / np.sum(probs))
        # Digits of each index in base `qudit_dim`, one column per qudit
        powers = self.qudit_dim ** np.arange(self.n_qudits - 1, -1, -1)
        digits = (indices[:, None] // powers) % self.qudit_dim
        bits = (np.array(self.eigenstates) == one_state)[digits]
        if p_false_pos > 0.0 or p_false_neg > 0.0:
            # Flip probability: p_false_neg if 1 is measured, else p_false_pos
            flip_probs = np.where(bits, p_false_neg, p_false_pos)
            bits = bits ^ (np.random.uniform(size=bits.shape) < flip_probs)

        # Count the bitstrings as integers, which is faster than as rows
        codes = bits @ (1 << np.arange(self.n_qudits - 1, -1, -1))
        return Counter(
            {
                format(int(code), f"0{self.n_qudits}b"): int(count)
                for code, count in zip(*np.unique(codes, return_counts=True))
            }
        )

    def entanglement_entropy(
        self,
        *,
        included_indices: Sequence[int] | None = None,
    ) -> float:
        """Compute the entropy between two parts of the system.

        The entropy between the two parts of the system. The returned value
        will be the von Neuman entropy of the system for the qubits specified
        by `included_indices`.

        Must use qubit indices as they are sorted in `Register.qubit_ids`.

        Args:
            included_indices: The indices of the qubits to include in the
                subpartition. Defauts to the first half of the qubits in the
                system. If the state has an odd number of qubits, the first
                half set by default will be the smaller one.

        Returns:
            The entropy between the two parts of the system. The returned value
            will refer to the subpartition made of the qubit indices which
            aren't part of `excluded_indices`.
        """
        if included_indices is None:
            included_indices = range(self.n_qudits // 2, self.n_qudits)

        indices = set(included_indices)

        excluded_indices = [
            indice for indice in range(self.n_qudits) if indice not in indices
        ]

        entropy = qutip.entropy_vn(self.to_qobj().ptrace(excluded_indices))

        return float(entropy)

    @classmethod
    def _from_state_amplitudes(
        cls: Type[QutipStateType],
        *,
        eigenstates: Sequence[Eigenstate],
        n_qudits: int,
        amplitudes: Mapping[str, complex],
    ) -> tuple[QutipStateType, Mapping[str, complex]]:
        """Construct the state from its basis states' amplitudes.

        Args:
            eigenstates: The basis states (e.g., ('r', 'g')).
            amplitudes: A mapping between basis state combinations and
                complex amplitudes.

        Returns:
            The state constructed from the amplitudes, the eigenstates and the
            amplitudes that defined the state.
        """
        qudit_dim = len(eigenstates)

        def make_qobj(basis_state: str) -> qutip.Qobj:
            return qutip.tensor(
                [
                    qutip.basis(qudit_dim, eigenstates.index(s))
                    for s in basis_state
                ]
            )

        # Start with an empty Qobj with the right dimension
        state = make_qobj(eigenstates[0] * n_qudits) * 0
        amps = {k: complex(v) for k, v in amplitudes.items()}
        for basis_state, amp in amps.items():
            state += amp * make_qobj(basis_state)

        return cls(state, eigenstates=eigenstates), amps

    def __repr__(self) -> str:
        return "\n".join(
            [
                "QutipState",
                "----------",
                f"Eigenstates: {self.eigenstates}",
                self._state.__repr__(),
            ]
        )

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, QutipState):
            return False
        return (
            self.eigenstates == other.eigenstates
            and self._state == other._state
        )

    def __rmul__(self: QutipStateType, scalar: float) -> QutipStateType:
        """Scales the state, as a density matrix, by a scalar factor.

        The state is first converted to a density matrix, so that the scalar
        acts as a probability weight (e.g. ``0.9 * g + 0.1 * x``).

        Args:
            scalar: The scalar factor, which must be non-negative.

        Returns:
            The scaled state, as a density matrix.
        """
        weight = float(scalar)
        if weight < 0:
            raise ValueError(
                "Can only scale a state by a non-negative weight; got "
                f"{scalar}."
            )
        return type(self)(
            weight * self.to_oper()._state,
            eigenstates=self.eigenstates,
        )

    def __add__(
        self: QutipStateType, other: QutipStateType, /
    ) -> QutipStateType:
        """Mixes two states by adding their density matrices.

        Both states are first converted to density matrices, so that the sum
        is a statistical mixture rather than a superposition.

        Args:
            other: The other state.

        Returns:
            The summed state, as a density matrix.
        """
        if not isinstance(other, QutipState):
            raise TypeError(
                "'__add__' expects a 'QutipState' instance, not "
                f"{type(other)}. Got {other!r}."
            )
        if self.n_qudits != other.n_qudits:
            raise ValueError(
                "Can only add states with the same number of qudits; got "
                f"{self.n_qudits} vs. {other.n_qudits}."
            )
        if self.eigenstates != other.eigenstates:
            raise ValueError(
                "Can only add states with the same eigenstates, in the same "
                f"order; got {self.eigenstates} vs. {other.eigenstates}."
            )
        return type(self)(
            self.to_oper()._state + other.to_oper()._state,
            eigenstates=self.eigenstates,
        )

    @staticmethod
    def _validate_shape(shape: tuple[int, int], qudit_dim: int) -> None:
        expected_n_qudits = math.log(shape[0], qudit_dim)
        if not np.isclose(expected_n_qudits, round(expected_n_qudits)):
            raise ValueError(
                f"A qutip.Qobj with shape {shape} is incompatible with "
                f"a system of {qudit_dim}-level qudits."
            )
