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
"""Defines the QutipConfig class."""
from __future__ import annotations

import warnings
from typing import Any, ClassVar, Literal

import numpy as np

from pulser.backend.config import EmulationConfig
from pulser_simulation.qutip_op import QutipOperator
from pulser_simulation.qutip_state import QutipState
from pulser_simulation.simulation import Solver


class QutipConfig(EmulationConfig[QutipState]):
    """The configuration of a QutipBackendV2.

    - Dedicated ``State`` class: :py:class:`pulser_simulation.QutipState`
    - Dedicated ``Operator`` class: :py:class:`pulser_simulation.QutipOperator`

    Args:
        observables: A sequence of observables to compute at specific
            evaluation times. The observables without specified evaluation
            times will use this configuration's 'default_evaluation_times'.
        sampling_rate: The fraction of samples to extract from the pulse
            sequence for emulation.
        default_evaluation_times: The default times at which observables
            are computed. Can be a sequence of relative times between 0
            (the start of the sequence) and 1 (the end of the sequence).
            Can also be specified as "Full", in which case every step in the
            emulation will also be an evaluation time.
        initial_state: The initial state from which emulation starts. If
            specified, the state type needs to be compatible with the emulator
            backend. If left undefined, defaults to starting with all qudits
            in the ground state. When the noise model has state preparation
            errors and leakage, and ``qutip.mesolve`` is used, each qudit of
            this all-ground state is instead in the error state 'x' with
            probability ``state_prep_error``.
        with_modulation: Whether to emulate the sequence with the programmed
            input or the expected output.
        prefer_device_noise_model: If the sequence's device has a default noise
            model, this option signals the backend to prefer it over the noise
            model given with this configuration.
        noise_model: An optional noise model to emulate the sequence with.
            Ignored if the sequence's device has default noise model and
            `prefer_device_noise_model=True`.
        solver: QuTiP solver selection. If the noise model has no collapse
            operators (i.e. no dephasing/relaxation/depolarizing/eff_noise
            terms), the simulation uses qutip.sesolve and the solver
            setting is ignored. If collapse operators are present, then:

            - ``Solver.DEFAULT``: auto-select ``qutip.mcsolve``
              for stochastic noise, otherwise ``qutip.mesolve``.

            - ``Solver.MCSOLVER``: use the Monte-Carlo
              solver ``qutip.mcsolve``.

            - ``Solver.MESOLVER``: use the master-equation
              solver ``qutip.mesolve``.
        print_progress: Whether to print which noise trajectory is
            being emulated.
        progress_bar: Whether or not to display the progress of the run
            of a trajectory inside qutip.
        extended_duration: Optional total sequence sampling/emulation duration
            (in ns). When set with ``with_modulation=True``, overrides the
            content-dependent fall-time buffer so the emulation window stays
            fixed regardless of pulse amplitude; a value below
            ``sequence.get_duration(include_fall_time=True)`` truncates the
            modulated output. Must be at least the sequence duration (or at
            least ``sequence_samples.max_duration`` when applied via
            ``QutipBackendV2.run_from_sequence_samples``, where samples can
            only be padded).

    See Also:
        EmulationConfig: The base configuration class for an EmulatorBackend.
    """

    # Whether to error if unexpected kwargs are received
    _enforce_expected_kwargs: ClassVar[bool] = True
    sampling_rate: float
    """The fraction of sequence samples to extract for emulation."""
    _state_type = QutipState
    _operator_type = QutipOperator

    solver: Solver
    extended_duration: int | None
    """Optional fixed emulation duration in ns."""

    def __init__(
        self,
        *,
        sampling_rate: float = 1.0,
        solver: (
            Solver | Literal["default", "MasterEquation", "MonteCarlo"]
        ) = Solver.DEFAULT,
        print_progress: bool = False,
        progress_bar: bool = False,
        extended_duration: int | None = None,
        **backend_options: Any,
    ):
        """Initializes a QutipConfig."""
        if backend_options.setdefault("interaction_matrix") is not None:
            raise NotImplementedError(
                "'QutipBackendV2' does not handle custom interaction matrices."
            )
        if not (0 < sampling_rate <= 1.0):
            raise ValueError(
                f"The sampling rate (`sampling_rate` = {sampling_rate}) must"
                " be greater than 0 and less than or equal to 1."
            )
        initial_state = backend_options.setdefault("initial_state")
        if initial_state and not isinstance(initial_state, QutipState):
            raise TypeError(
                "If provided, `initial_state` must be an instance of "
                f"`QutipState`, not {type(initial_state)}. Got "
                f"{initial_state!r}."
            )
        if "noise_model" in backend_options and backend_options[
            "noise_model"
        ].samples_per_run not in [None, 1]:
            warnings.warn(
                f"The number of samples per run (`samples_per_run` "
                f"= {backend_options['noise_model'].samples_per_run}) "
                f"is ignored when using QutipBackendV2.",
                stacklevel=2,
            )

        # TODO: Replace with this when Python >= 3.12
        # if solver in Solver:
        try:
            solver = Solver(solver)
        except ValueError:
            allowed_str = ", ".join(s.value for s in Solver)
            raise ValueError(
                f"Invalid solver '{solver}'. "
                f"Allowed solvers are: {allowed_str}."
            )

        if extended_duration is not None and (
            isinstance(extended_duration, bool)
            or not isinstance(extended_duration, int)
        ):
            raise TypeError(
                "When defined, `extended_duration` must be an integer, "
                f"not {type(extended_duration)}."
            )
        if extended_duration is not None and extended_duration <= 0:
            raise ValueError(
                "`extended_duration` must be strictly positive, "
                f"got {extended_duration}."
            )

        super().__init__(
            sampling_rate=sampling_rate,
            solver=Solver(solver),
            print_progress=print_progress,
            progress_bar=progress_bar,
            extended_duration=extended_duration,
            **backend_options,
        )

    def _expected_kwargs(self) -> set[str]:
        return super()._expected_kwargs() | {
            "sampling_rate",
            "solver",
            "print_progress",
            "progress_bar",
            "extended_duration",
        }

    def _get_sampling_indices(self, total_duration_ns: int) -> np.ndarray:
        """Calculates the indices at which samples are taken."""
        return self._calculate_sampling_indices(
            self.sampling_rate, total_duration_ns
        )

    @staticmethod
    def _calculate_sampling_indices(
        sampling_rate: float, total_duration_ns: int
    ) -> np.ndarray:
        return np.linspace(
            0,
            total_duration_ns - 1,
            int(sampling_rate * total_duration_ns),
            dtype=int,
        )

    def _get_legacy_evaluation_times(
        self, total_duration_ns: int
    ) -> Literal["Full"] | np.ndarray:
        extra_eval_times: set[float] = set()
        if self.callbacks:
            return "Full"
        for obs in self.observables:
            if obs.evaluation_times is not None:
                extra_eval_times.update(obs.evaluation_times)

        rel_eval_times = self.default_evaluation_times
        if extra_eval_times:
            if isinstance(rel_eval_times, str) and rel_eval_times == "Full":
                rel_eval_times = (
                    self._get_sampling_indices(total_duration_ns)
                    / total_duration_ns
                )
            rel_eval_times = np.union1d(rel_eval_times, list(extra_eval_times))

        return (
            "Full"
            if isinstance(rel_eval_times, str) and rel_eval_times == "Full"
            else rel_eval_times * total_duration_ns * 1e-3
        )
