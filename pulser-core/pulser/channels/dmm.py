# Copyright 2023 Pulser Development Team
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
"""Defines the detuning map modulator."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal, Optional

import numpy as np

import pulser.math as pm
from pulser.channels.base_channel import Channel, _format_violation_times
from pulser.json.utils import get_dataclass_defaults
from pulser.pulse import Pulse
from pulser.register.weight_maps import DetuningMap

OPTIONAL_ABSTR_DMM_FIELDS = [
    "total_bottom_detuning",
    "min_avg_abs_detuning",
    "top_detuning",
    "total_top_detuning",
]


@dataclass(init=True, frozen=True)
class DMM(Channel):
    """Defines a Detuning Map Modulator (DMM) Channel.

    A Detuning Map Modulator can be used to define `Global` detuning Pulses
    (of zero amplitude and phase). These detuning Pulses are locally weighted
    by the weights of a `DetuningMap`, such that qubits experience a detuning
    map spot i.e. a detuning pulse equal to
    (detuning map weight on this qubit)*(detuning pulse value).

    By default, this Channel targets the transition between the ground and
    rydberg states, thus encoding the 'ground-rydberg' basis. The detuning of
    the pulses added to it has to be negative, such that each detuning map
    spot is between 0 and `bottom_detuning`, and that the sum of all the
    detuning map spots is above `total_bottom_detuning`.

    It can also target the transition between two rydberg states, thus
    encoding the 'XY' basis. The detuning of the pulses added to it then has
    to be positive, such that each detuning map spot is between 0 and
    `top_detuning`, and that the sum of all the detuning map spots is below
    `total_top_detuning`.

    Note:
        The protocol to add pulses to the DMM Channel is by default
        "no-delay".

    Args:
        bottom_detuning: Minimum possible detuning per detuning map spot
            (in rad/µs); must be below zero. Only for a DMM addressing the
            'ground-rydberg' basis.
        total_bottom_detuning: Minimum possible total detuning summed over all
            detuning map spots (in rad/µs); must be below zero. Only for a
            DMM addressing the 'ground-rydberg' basis.
        min_avg_abs_detuning: The minimum acceptable value for the average
            absolute detuning (in rad/µs) applied on any detuning
            map spot (when not 0). Defaults to 0.
        basis: The basis addressed by this DMM, either 'ground-rydberg' or
            'XY'. Defaults to 'ground-rydberg'.
        top_detuning: Maximum possible detuning per detuning map spot
            (in rad/µs); must be above zero. Only for a DMM addressing the
            'XY' basis.
        total_top_detuning: Maximum possible total detuning summed over all
            detuning map spots (in rad/µs); must be above zero. Only for a
            DMM addressing the 'XY' basis.
        clock_period: The duration of a clock cycle (in ns). The duration of a
            pulse or delay instruction is enforced to be a multiple of the
            clock cycle.
        min_duration: The shortest duration an instruction can take.
        max_duration: The longest duration an instruction can take.
        mod_bandwidth: The modulation bandwidth (in MHz), following Pulser's
            non-standard definition (the frequency at 75% amplitude
            attenuation).
    """

    bottom_detuning: float | None = None
    total_bottom_detuning: float | None = None
    min_avg_abs_detuning: float = 0.0
    basis: Literal["ground-rydberg", "XY"] = "ground-rydberg"
    top_detuning: float | None = None
    total_top_detuning: float | None = None
    addressing: Literal["Global"] = field(
        default="Global", init=False, repr=False
    )
    max_abs_detuning: Optional[float] = field(
        default=None, init=False, repr=False
    )
    max_amp: float = field(default=0, init=False, repr=False)
    min_retarget_interval: Optional[int] = field(
        default=None, init=False, repr=False
    )
    fixed_retarget_t: Optional[int] = field(
        default=None, init=False, repr=False
    )
    max_targets: Optional[int] = field(default=None, init=False, repr=False)
    propagation_dir: tuple[float, float, float] | None = field(
        default=None, init=False, repr=False
    )
    min_avg_amp: float = field(default=0, init=False, repr=False)
    custom_phase_jump_time: int | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        # Each basis bounds the detuning with its own pair of limits
        local_limit, total_limit = self._detuning_limits
        for limit in (
            "bottom_detuning",
            "total_bottom_detuning",
            "top_detuning",
            "total_top_detuning",
        ):
            value = getattr(self, limit)
            if value is not None and limit not in self._detuning_limits:
                raise ValueError(
                    f"A DMM addressing the {self.basis!r} basis can't define "
                    f"{limit!r} (got {value}); its detuning is bounded by "
                    f"{local_limit!r} and {total_limit!r} instead."
                )
        if self.bottom_detuning and self.bottom_detuning > 0:
            raise ValueError(
                "'bottom_detuning' must be negative (got "
                f"{self.bottom_detuning})."
            )
        if self.total_bottom_detuning:
            if self.total_bottom_detuning > 0:
                raise ValueError(
                    "'total_bottom_detuning' must be negative "
                    f"(got {self.total_bottom_detuning})."
                )
            if (
                self.bottom_detuning
                and self.bottom_detuning < self.total_bottom_detuning
            ):
                raise ValueError(
                    f"'total_bottom_detuning' (got "
                    f"{self.total_bottom_detuning}) must be lower than "
                    f"'bottom_detuning' (got {self.bottom_detuning})."
                )
        if self.top_detuning and self.top_detuning < 0:
            raise ValueError(
                "'top_detuning' must be positive (got "
                f"{self.top_detuning})."
            )
        if self.total_top_detuning:
            if self.total_top_detuning < 0:
                raise ValueError(
                    "'total_top_detuning' must be positive "
                    f"(got {self.total_top_detuning})."
                )
            if (
                self.top_detuning
                and self.top_detuning > self.total_top_detuning
            ):
                raise ValueError(
                    f"'total_top_detuning' (got "
                    f"{self.total_top_detuning}) must be higher than "
                    f"'top_detuning' (got {self.top_detuning})."
                )
        if self.min_avg_abs_detuning < 0:
            raise ValueError(
                "'min_avg_abs_detuning' must be non-negative "
                f"(got {self.min_avg_abs_detuning})."
            )
        if (
            self.bottom_detuning
            and self.min_avg_abs_detuning >= -self.bottom_detuning
        ):
            bottom_detuning = self.bottom_detuning
            raise ValueError(
                f"'min_avg_abs_detuning' (got {self.min_avg_abs_detuning}) "
                f"must be lower than or equal to {-bottom_detuning=}."
            )
        if (
            self.top_detuning
            and self.min_avg_abs_detuning >= self.top_detuning
        ):
            top_detuning = self.top_detuning
            raise ValueError(
                f"'min_avg_abs_detuning' (got {self.min_avg_abs_detuning}) "
                f"must be lower than or equal to {top_detuning=}."
            )

    @property
    def _detuning_sign(self) -> int:
        """The sign the detuning applied by this DMM must have."""
        return 1 if self.basis == "XY" else -1

    @property
    def _detuning_limits(self) -> tuple[str, str]:
        """The local and total limits of the detuning in the DMM's basis."""
        if self.basis == "XY":
            return ("top_detuning", "total_top_detuning")
        return ("bottom_detuning", "total_bottom_detuning")

    @property
    def _internal_param_valid_options(self) -> dict[str, tuple[str, ...]]:
        """Internal parameters and their valid options."""
        return {
            **super()._internal_param_valid_options,
            "basis": ("ground-rydberg", "XY"),
        }

    def _undefined_fields(self) -> list[str]:
        local_limit, total_limit = self._detuning_limits
        optional = [local_limit, "max_duration", total_limit]
        return [field for field in optional if getattr(self, field) is None]

    def is_virtual(self) -> bool:
        """Whether the channel is virtual (i.e. partially defined)."""
        return bool(self._undefined_fields())

    def validate_pulse(
        self,
        pulse: Pulse,
        detuning_map: DetuningMap = DetuningMap(
            trap_coordinates=[(0, 0)], weights=[1.0]
        ),
    ) -> None:
        """Checks if a pulse can be executed via this DMM on a DetuningMap.

        Args:
            pulse: The pulse to validate.
            detuning_map: The detuning map on which the pulse is applied
                (defaults to a detuning map with weight 1.0).
        """
        super().validate_pulse(pulse)
        detuning = pulse.detuning.samples.as_array(detach=True)
        sign = self._detuning_sign
        local_limit, total_limit = (
            getattr(self, limit) for limit in self._detuning_limits
        )
        # The limits are a bottom in 'ground-rydberg' and a top in 'XY'
        if sign > 0:
            banned, extremum, side = "negative", "maximum", "top"
            exceeds, keep = "above", "below"
        else:
            banned, extremum, side = "positive", "minimum", "bottom"
            exceeds, keep = "below", "above"
        # Check that the detuning has the sign imposed by the basis
        wrong_sign = sign * detuning < -pm.VALIDATION_TOLERANCE
        if np.any(wrong_sign):
            raise ValueError(
                f"The detuning in a DMM addressing the {self.basis} basis "
                f"must not be {banned}; it is {banned} at "
                f"{_format_violation_times(wrong_sign)} in detuning "
                f"{pulse.detuning!r}."
            )
        # Check that the detuning on each atom is within the local limit
        extreme_detuning = np.max(detuning) if sign > 0 else np.min(detuning)
        max_weight = np.max(detuning_map.weights)
        if (
            local_limit is not None
            and sign * max_weight * extreme_detuning
            > sign * local_limit + pm.VALIDATION_TOLERANCE
        ):
            raise ValueError(
                f"For a detuning map with a maximum weight of {max_weight},"
                f" a DMM pulse with {extremum} detuning {extreme_detuning} "
                f"rad/µs goes {exceeds} the local {side} "
                f"detuning of the DMM ({local_limit} rad/µs). "
                f"To respect this constraint, keep the detuning {keep} "
                f"{local_limit/max_weight} rad/µs. Got pulse "
                f"{pulse!r}."
            )
        # Check that the total detuning is within the total limit
        sum_weight = np.sum(detuning_map.weights)
        if (
            total_limit is not None
            and sign * sum_weight * extreme_detuning
            > sign * total_limit + pm.VALIDATION_TOLERANCE
        ):
            raise ValueError(
                "For a detuning map with a total summed weight of "
                f"{sum_weight}, the total applied detuning from a DMM pulse "
                f"with {extremum} detuning {extreme_detuning} rad/µs goes "
                f"{exceeds} the total {side} detuning "
                f"of the DMM ({total_limit} rad/µs). "
                f"To respect this constraint, keep the detuning {keep} "
                f"{total_limit/sum_weight} rad/µs."
            )

        weights_arr = np.array(detuning_map.weights)
        non_zero_weight_inds = np.nonzero(weights_arr)
        assert len(non_zero_weight_inds) == 1, "Weights array is not 1D"
        if len(non_zero_weight_inds[0]) == 0:
            # All weights are zero, skip min_avg_abs_detuning validation
            return

        avg_abs_detuning = np.average(np.abs(detuning))
        min_non_zero_weight = np.min(weights_arr[non_zero_weight_inds])
        weighted_avg = min_non_zero_weight * avg_abs_detuning
        if (
            pm.VALIDATION_TOLERANCE
            < weighted_avg
            < self.min_avg_abs_detuning - pm.VALIDATION_TOLERANCE
        ):
            raise ValueError(
                "For a detuning map with a minimum non-zero weight of "
                f"{min_non_zero_weight}, a DMM pulse with an average "
                f"absolute detuning of {avg_abs_detuning:.3g} rad/µs does not"
                " respect the minimum threshold for the average absolute "
                f"detuning of the DMM ({self.min_avg_abs_detuning} rad/µs)."
                f" Got pulse {pulse!r}."
            )

    def _to_abstract_repr(self, id: str) -> dict[str, Any]:
        all_fields = fields(self)
        defaults = get_dataclass_defaults(all_fields)
        params = super()._to_abstract_repr(id)
        for p in OPTIONAL_ABSTR_DMM_FIELDS:
            if params[p] == defaults[p]:
                params.pop(p, None)
        return params


def _dmm_id_from_name(dmm_name: str) -> str:
    """Converts a dmm_name into a dmm_id.

    As a reminder the dmm_name is generated automatically from dmm_id
    as dmm_id_{number of times dmm_id has been called}.

    Args:
        dmm_name: The dmm_name to convert.

    Returns:
        The associated dmm_id.
    """
    return "_".join(dmm_name.split("_")[0:2])


def _get_dmm_name(dmm_id: str, channels: list[str]) -> str:
    """Get the dmm_name to add a dmm_id to a list of channels.

    Counts the number of channels starting by dmm_id, generates the
    dmm_name as dmm_id_{number of times dmm_id has been called}.

    Args:
        dmm_id: the id of the DMM to add to the list of channels.
        channels: a list of channel names.

    Returns:
        The associated dmm_name.
    """
    dmm_count = len(
        [key for key in channels if _dmm_id_from_name(key) == dmm_id]
    )
    if dmm_count == 0:
        return dmm_id
    return dmm_id + f"_{dmm_count}"
