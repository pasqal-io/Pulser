# Copyright 2025 Pulser Development Team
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

import dataclasses
import math
import re
from unittest.mock import patch

import numpy as np
import pytest
import qutip
from tests.constants import C3_LEVEL_70

import pulser
from pulser.backend.default_observables import (
    BitStrings,
    Energy,
    EnergyVariance,
    Expectation,
    Fidelity,
    Occupation,
    StateResult,
)
from pulser.backend.observable import Callback
from pulser.channels.dmm import DMM
from pulser.devices import AnalogDevice
from pulser.sampler import sample
from pulser_simulation.qutip_backend import QutipBackendV2
from pulser_simulation.qutip_config import QutipConfig, Solver
from pulser_simulation.qutip_op import QutipOperator
from pulser_simulation.qutip_state import QutipState
from pulser_simulation.simulation import QutipEmulator


class CountCalls(Callback):
    def __init__(self):
        """Simple callback that counts how often it's been called.

        The count can be queried after the simulation from self.counter.
        """
        self.counter = 0

    def __call__(self, **kwargs):
        self.counter += 1


def sequence(device: pulser.devices.Device | None = None):
    Omega_max = 4 * 2 * math.pi
    U = Omega_max / 2
    delta_0 = -6 * U
    delta_f = 2 * U
    t_rise = 500
    t_fall = 1000
    t_sweep = int((delta_f - delta_0) / (2 * np.pi * 10) * 1000)

    R_interatomic = pulser.devices.MockDevice.rydberg_blockade_radius(U)
    reg = pulser.Register.rectangle(1, 2, R_interatomic, prefix="q")

    rise = pulser.Pulse.ConstantDetuning(
        pulser.waveforms.RampWaveform(t_rise, 0.0, Omega_max), delta_0, 0.0
    )
    sweep = pulser.Pulse.ConstantAmplitude(
        Omega_max,
        pulser.waveforms.RampWaveform(t_sweep, delta_0, delta_f),
        0.0,
    )
    fall = pulser.Pulse.ConstantDetuning(
        pulser.waveforms.RampWaveform(t_fall, Omega_max, 0.0), delta_f, 0.0
    )

    seq = pulser.Sequence(
        reg, device if device is not None else pulser.devices.MockDevice
    )
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(rise, "ising_global")
    seq.add(sweep, "ising_global")
    seq.add(fall, "ising_global")

    return seq


def test_callback():
    seq = sequence()

    config = QutipConfig(
        callbacks=[CountCalls()],
    )
    backend = QutipBackendV2(seq, config=config)
    backend.run()
    assert backend._config.callbacks[0].counter == seq.get_duration() + 1

    config = QutipConfig(
        callbacks=[CountCalls()],
        noise_model=pulser.NoiseModel(amp_sigma=0.1),
        n_trajectories=1,
    )
    backend = QutipBackendV2(seq, config=config)
    backend.run()
    assert backend._config.callbacks[0].counter == seq.get_duration() + 1


def test_qutip_backend_v2_energy(capfd):
    seq = sequence()
    with pytest.raises(
        TypeError,
        match=re.escape(
            "'config' must be an instance of 'EmulationConfig', not "
            "<class 'str'>. Got 'tralala'."
        ),
    ):
        QutipBackendV2(seq, config="tralala")

    config = QutipConfig(
        default_evaluation_times="Full",
        observables=[
            StateResult(),
            Energy(evaluation_times=[0.001 * n for n in range(1001)]),
        ],
        print_progress=True,
    )
    backend = QutipBackendV2(seq, config=config)
    results = backend.run()
    assert results.get_result_times("state") != results.get_result_times(
        "energy"
    )
    out, _ = capfd.readouterr()
    assert out == "Emulating Trajectory 1/1\n"
    assert (
        results.get_result("energy", 0.0)
        == results.energy[0]
        == pytest.approx(0.0)
    )
    assert results.get_result("energy", 0.5) == pytest.approx(
        qutip.expect(
            backend._sim_obj.get_hamiltonian(seq.get_duration() // 2),
            results.state[len(results.state) // 2].to_qobj(),
        ),
        rel=1e-5,
    )
    assert (
        results.get_result("energy", 1.0)
        == results.energy[-1]
        == pytest.approx(
            qutip.expect(
                backend._sim_obj.get_hamiltonian(seq.get_duration()),
                results.state[-1].to_qobj(),
            )
        )
    )


@pytest.mark.parametrize("print_progress", [True, False])
def test_qutip_backend_v2_default_noise_model(capfd, print_progress):
    noisy_device = dataclasses.replace(
        pulser.devices.MockDevice,
        noise_model=pulser.NoiseModel(dephasing_rate=0.01, temperature=50),
    )

    config = QutipConfig(
        observables=[
            StateResult(evaluation_times=[1.0]),
        ],
        noise_model=pulser.NoiseModel(p_false_neg=0.1),
        prefer_device_noise_model=True,
        initial_state=QutipState(
            qutip.tensor([qutip.basis(2, 0) for _ in range(2)]),
            eigenstates=("r", "g"),
        ),
        n_trajectories=2,
        print_progress=print_progress,
    )

    backend = QutipBackendV2(sequence(noisy_device), config=config)

    # The QutipEmulator should use the device noise model as per the config
    assert backend._sim_obj._hamiltonian_data.noise_model.p_false_neg == 0.0
    assert backend._sim_obj._hamiltonian_data.noise_model.temperature == 50
    assert (
        backend._sim_obj._hamiltonian_data.noise_model.dephasing_rate == 0.01
    )

    # However, the config will contain the given noise model
    assert backend._config.noise_model.p_false_neg == 0.1

    backend.run()
    out, _ = capfd.readouterr()
    assert out == (
        "Emulating Trajectory 1/2\nEmulating Trajectory 2/2\n"
        if print_progress
        else ""
    )


def test_qutip_backend_v2_stochastic_noise():
    np.random.seed(123)

    def get_noise_model(samples_per_run: int) -> pulser.NoiseModel:
        return pulser.NoiseModel(
            temperature=50.0,
            p_false_neg=0.01,
            amp_sigma=1e-3,
            samples_per_run=samples_per_run,
        )

    config = QutipConfig(
        default_evaluation_times=(1.0,),
        observables=[
            StateResult(evaluation_times=[1.0]),
            Occupation(evaluation_times=[0.001 * n for n in range(1001)]),
        ],
        noise_model=get_noise_model(samples_per_run=1),
        n_trajectories=30,
    )
    seq = sequence()
    backend = QutipBackendV2(seq, config=config)

    # Check trajectories are passed to _sim_obj
    assert backend._sim_obj.n_trajectories == config.n_trajectories

    results = backend.run()

    # Same run with old API
    with pytest.warns(
        DeprecationWarning, match="Setting samples_per_run different to 1 is"
    ):
        qutip_emulator = QutipEmulator.from_sequence(
            seq,
            noise_model=get_noise_model(samples_per_run=100),
            n_trajectories=30,
        )
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        results_old_api = qutip_emulator.run()

    times = results.get_result_times("occupation")
    occupation = np.array([x[0] for x in results.occupation])

    indices = np.searchsorted(
        results_old_api._sim_times,
        np.array([int(t * seq.get_duration()) * 1e-3 for t in times]),
    )

    occupation_old_api = results_old_api.expect(
        [qutip.tensor([qutip.basis(2, 0).proj(), qutip.qeye(2)])]
    )[0][indices]

    assert np.max(np.abs(occupation - occupation_old_api)) < 0.03


def test_mcsolve_runs_all_trajectories():
    # State preparation errors are the only random noise here, so identical
    # noise trajectories are grouped, but each one must still get its own
    # Monte Carlo trajectory
    np.random.seed(123)
    config = QutipConfig(
        noise_model=pulser.NoiseModel(
            state_prep_error=0.2, relaxation_rate=1.0
        ),
        n_trajectories=50,
        observables=[Occupation(evaluation_times=[1.0])],
    )
    with patch("qutip.mcsolve", wraps=qutip.mcsolve) as mcsolve:
        QutipBackendV2(sequence(), config=config).run()
    # Fewer solver calls than trajectories, because of the grouping
    assert mcsolve.call_count < config.n_trajectories
    assert (
        sum(call.kwargs["ntraj"] for call in mcsolve.call_args_list)
        == config.n_trajectories
    )


def test_qutip_backend_v2_eval_times_rounding():

    # This was originally used to reproduce a bug where the legacy evaluation
    # times went above the maximum duration due to a rounding error

    n_points = 100

    # Sweeping duration values in multiples of the clock period
    # In each case, trying to get 100 evaluation points
    for duration in range(400, 600, 4):
        reg = pulser.Register({"q0": (-5, 0), "q1": (5, 0)})
        seq = pulser.Sequence(reg, pulser.AnalogDevice)
        seq.declare_channel("rydberg_global", "rydberg_global")

        amp_wf = pulser.ConstantWaveform(duration, np.pi)
        det_wf = pulser.ConstantWaveform(duration, 0.0)
        seq.add(pulser.Pulse(amp_wf, det_wf, 0), "rydberg_global")

        evaluation_times = np.linspace(0, 1, n_points).tolist()

        obs = [pulser.backend.StateResult(evaluation_times=evaluation_times)]
        config = pulser.backend.EmulationConfig(observables=obs)

        backend = QutipBackendV2(seq, config=config)

        result = backend.run().state

        assert len(result) == n_points


@pytest.mark.parametrize("amp_sigma", [0.0, 1.0])
def test_leakage(amp_sigma):
    natoms = 2
    reg = pulser.Register.rectangle(1, natoms, spacing=1000.0, prefix="q")

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 500
    pulse = pulser.Pulse.ConstantPulse(duration, np.pi, 0.0, 0.0)
    seq.add(pulse, "ch0")

    # pulser convention of basis
    basisx = np.array([0.0, 0.0, 1.0]).reshape(3, 1)
    basisg = np.array([0.0, 1.0, 0.0]).reshape(3, 1)
    basisr = np.array([1.0, 0.0, 0.0]).reshape(3, 1)

    rate = 0.5
    eff_rate = [rate, rate]
    eff_ops = [basisx @ basisr.T, basisx @ basisg.T]  # |x><r| and |x><g|

    noise_model = pulser.NoiseModel(
        eff_noise_rates=eff_rate,
        eff_noise_opers=eff_ops,
        with_leakage=True,
        amp_sigma=amp_sigma,
    )

    eval_times = [1.0]
    qutip_config = QutipConfig(
        default_evaluation_times=eval_times,
        observables=[StateResult(evaluation_times=eval_times)],
        noise_model=noise_model,
        solver=Solver.MESOLVER,
        n_trajectories=1,
    )

    qutip_sim = QutipBackendV2(seq, config=qutip_config)
    result_qut = qutip_sim.run()
    eigenstates = ("r", "g", "x")

    both_leaked = QutipOperator(
        qutip.tensor(
            [qutip.Qobj(basisx @ basisx.T), qutip.Qobj(basisx @ basisx.T)]
        ),
        eigenstates,
    )

    p_no_leaked = np.zeros((3, 3))
    p_no_leaked[0, 0] = 1.0
    p_no_leaked[1, 1] = 1.0

    one_leaked = QutipOperator(
        qutip.tensor([qutip.Qobj(basisx @ basisx.T), qutip.Qobj(p_no_leaked)]),
        eigenstates,
    ) + QutipOperator(
        qutip.tensor([qutip.Qobj(p_no_leaked), qutip.Qobj(basisx @ basisx.T)]),
        eigenstates,
    )
    no_leaked = QutipOperator(
        qutip.tensor([qutip.Qobj(p_no_leaked), qutip.Qobj(p_no_leaked)]),
        eigenstates,
    )

    assert one_leaked.expect(result_qut.final_state) == pytest.approx(
        2
        * (1 - math.exp(-rate * duration / 1000))
        * math.exp(-rate * duration / 1000)
    )
    assert no_leaked.expect(result_qut.final_state) == pytest.approx(
        math.exp(-2 * rate * duration / 1000)
    )
    assert both_leaked.expect(result_qut.final_state) == pytest.approx(
        (1 - math.exp(-rate * duration / 1000)) ** 2
    )


@pytest.mark.parametrize(
    "solver, temperature, n_trajectories",
    [
        (Solver.MESOLVER, 0.0, None),
        # mcsolve still samples bad atoms in each trajectory
        (Solver.MCSOLVER, 0.0, 1000),
        # The doppler noise needs trajectories, each one starting with the
        # state preparation errors in the initial state
        (Solver.MESOLVER, 50.0, 50),
    ],
)
def test_state_prep_errors_with_leakage(solver, temperature, n_trajectories):
    # Far apart atoms that are fully excited, unless badly prepared
    reg = pulser.Register.rectangle(1, 2, spacing=1000.0, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(500, 2 * np.pi, 0.0, 0.0), "ch0")
    leak = np.zeros((3, 3))
    leak[2, 0] = 1.0  # |x><r|, with a zero rate
    state_prep_error = 0.2
    qutip_config = QutipConfig(
        observables=[StateResult(evaluation_times=[1.0])],
        noise_model=pulser.NoiseModel(
            state_prep_error=state_prep_error,
            with_leakage=True,
            eff_noise_rates=[0.0],
            eff_noise_opers=[leak],
            temperature=temperature,
        ),
        solver=solver,
        n_trajectories=n_trajectories,
    )
    np.random.seed(123)
    final_state = QutipBackendV2(seq, config=qutip_config).run().final_state

    r_proj = np.zeros((3, 3))
    r_proj[0, 0] = 1.0
    q0_in_r = QutipOperator(
        qutip.tensor(qutip.Qobj(r_proj), qutip.qeye(3)), ("r", "g", "x")
    )
    assert q0_in_r.expect(final_state) == pytest.approx(
        1 - state_prep_error, abs=0.03
    )


def test_register_detuning_detection():
    natoms = 2
    reg = pulser.Register.rectangle(1, natoms, spacing=1000.0, prefix="q")

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 500
    pulse = pulser.Pulse.ConstantPulse(duration, np.pi, 0.0, 0.0)
    seq.add(pulse, "ch0")

    noise_model = pulser.NoiseModel(
        trap_depth=1.0,
        trap_waist=1.0,
        temperature=50.0,
        disable_doppler=True,
        detuning_sigma=5.0,
    )

    assert set(noise_model.noise_types) == {"register", "detuning"}

    eval_times = [1.0]
    qutip_config = QutipConfig(
        default_evaluation_times=eval_times,
        observables=[StateResult(evaluation_times=eval_times)],
        noise_model=noise_model,
        n_trajectories=10,
    )

    qutip_sim = QutipBackendV2(seq, config=qutip_config)
    result_qut = qutip_sim.run()
    assert result_qut.final_state._state.shape == (4, 4)  # density matrix


def test_config_type():
    assert QutipBackendV2.config_type is QutipConfig


def test_aggregation():
    reg = pulser.Register({"q0": [-1e5, 0], "q1": [1e5, 0], "q2": [0, 1e5]})
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(100, np.pi), 0.0, 0.0
        ),
        "ryd",
    )

    occup = Occupation(evaluation_times=[1.0])
    state = StateResult(evaluation_times=[1.0])
    bitstrings = BitStrings(evaluation_times=[1.0])
    variance = EnergyVariance(evaluation_times=[1.0])

    qutip_config = QutipConfig(
        observables=(occup, state, bitstrings, variance),
        n_trajectories=5,
        noise_model=pulser.NoiseModel(state_prep_error=1 / 3),
    )
    with pytest.warns(
        UserWarning, match="Skipping aggregation of `energy_variance`."
    ):
        with patch(
            "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
        ) as bad_atoms_mock:
            # The bad qubits for each trajectory (0,0,1,1,2 respectively)
            # and a 6th item for the noiseless hamiltonian
            bad_atoms_mock.side_effect = [
                np.array([0.1, 0.5, 0.6]),
                np.array([0.1, 0.5, 0.6]),
                np.array([0.5, 0.1, 0.6]),
                np.array([0.5, 0.1, 0.6]),
                np.array([0.5, 0.6, 0.1]),
                np.array([0.1, 0.2, 0.3]),
            ]
            qutip_backend = QutipBackendV2(seq, config=qutip_config)
            qutip_results = qutip_backend.run()

    expected_state = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert np.allclose(
        qutip_results.final_state.to_qobj().full(), expected_state, atol=1e-4
    )
    assert np.allclose(
        qutip_results.occupation[-1], np.array([0.6, 0.6, 0.8]), atol=1e-4
    )
    assert qutip_results.final_bitstrings == {
        "011": 2000,
        "101": 2000,
        "110": 1000,
    }
    assert "energy_variance" not in qutip_results.get_result_tags()

    # Check that the results are accessible via the original observables
    # i.e. that the UUIDs were preserved in the aggregation
    for obs_ in (occup, state, bitstrings):
        assert qutip_results.get_result_times(obs_) == [1.0]


def test_rounding_error_eval_time_duplication():
    seq = pulser.Sequence(
        pulser.Register.square(1, prefix="q"), pulser.AnalogDevice
    )
    seq.declare_channel("rydberg_global", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(1000, 1, 0, 0), "rydberg_global")

    dt = 0.001
    evaluation_times = np.linspace(0.0, 1.0, int(1 / dt + 1))
    config = QutipConfig(
        observables=[
            BitStrings(evaluation_times=evaluation_times),
            BitStrings(
                # This particular rounding error got repeated in the
                # results due to rounding errors
                evaluation_times=[0.49299999999999994],
                tag_suffix="mod",
            ),
        ]
    )
    # It works because the rounding error was fixed
    emu_backend = QutipBackendV2(seq, config=config)
    emu_backend.run()


@pytest.mark.parametrize("amp_sigma", [0.0, 0.5])
def test_output_state_normalization(amp_sigma):
    # The original issue was triggered with amp_sigma=0.5
    # In which case the norm of the output state was 1.000012
    # to test the noiseless path, we manually apply the amplitude fluctuation
    factor = 1.2357175818662465 if not amp_sigma else 1.0

    # 2. Creating the Register
    R_interatomic = 5  # um
    register = pulser.Register.hexagon(1, R_interatomic, prefix="q")

    seq = pulser.Sequence(register, pulser.MockDevice)

    # 3. Picking the channels
    seq.declare_channel("rydberg_global", "rydberg_global")

    # 4. Adding the pulses

    # Parameters in rad/µs
    U = pulser.AnalogDevice.interaction_coeff / R_interatomic**6

    # Time parameters
    total_duration = 4000  # in ns
    interp_pts = np.linspace(0, 1, 4)  # between 0 and 1

    seq.add(
        pulser.Pulse(
            pulser.InterpolatedWaveform(
                total_duration,
                U * np.array([1e-9, 0.22, 0.2181, 1e-9]) * factor,
                times=interp_pts,
            ),
            pulser.InterpolatedWaveform(
                total_duration,
                U * np.array([-1, 0.0556, 0.332, 1]),
                times=interp_pts,
            ),
            0,
        ),
        "rydberg_global",
    )

    # Start from the default_config and add any noise
    noise_model = pulser.NoiseModel(amp_sigma=amp_sigma)
    default_config = QutipBackendV2.default_config
    np.random.seed(1234)
    config = default_config.with_changes(noise_model=noise_model)
    qutip_bknd_custom = QutipBackendV2(seq, config=config)
    results = qutip_bknd_custom.run()
    final_state = results.final_state
    assert final_state._state.norm() < 1 + 1e-8

    np.random.seed(1234)
    config = default_config.with_changes(
        noise_model=noise_model,
        observables=[
            Fidelity(final_state)
        ],  # easiest way to get a fidelity close to 1
    )
    qutip_bknd_custom = QutipBackendV2(seq, config=config)
    results = qutip_bknd_custom.run()
    assert results.fidelity[-1] < 1 + 1e-8


def test_run_twice():
    seq = sequence()
    noise_model = pulser.NoiseModel(
        trap_depth=1.0,
        trap_waist=1.0,
        temperature=50.0,
        disable_doppler=True,
        detuning_sigma=5.0,
    )

    eval_times = [1.0]
    qutip_config = QutipConfig(
        default_evaluation_times=eval_times,
        observables=[StateResult(evaluation_times=eval_times)],
        noise_model=noise_model,
        n_trajectories=10,
    )
    backend = QutipBackendV2(seq, config=qutip_config)
    results1 = backend.run()
    results2 = backend.run()
    s1 = results1.final_state._state
    s2 = results2.final_state._state
    assert s1.overlap(s2) / (s1.norm() * s2.norm()) != pytest.approx(1.0)


def test_dmm_temperature_without_spot_waist():
    reg = pulser.Register.from_coordinates(
        [(0.0, 0.0), (6.0, 0.0)], center=False, prefix="q"
    )
    det_map = reg.define_detuning_map({"q0": 1.0, "q1": 0.5})

    mock_device = dataclasses.replace(
        AnalogDevice.to_virtual(),
        dmm_objects=(DMM(),),
        reusable_channels=True,
    )

    seq = pulser.Sequence(reg, mock_device)
    seq.declare_channel("ch0", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, -1, 0), "ch0")
    seq.config_detuning_map(det_map, "dmm_0")
    seq.add_dmm_detuning(pulser.ConstantWaveform(100, -10), "dmm_0")

    config = QutipConfig(
        noise_model=pulser.NoiseModel(
            trap_waist=1, trap_depth=1, temperature=0.5
        ),
        observables=[StateResult(evaluation_times=[1.0])],
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Combining register noise with a DMM requires"
            " `detuning_map_spot_waist` to be defined. If not defined, atom"
            " thermal motion can lead to non-physical effects; sequence uses"
            " DMM channels ['dmm_0']."
        ),
    ):
        QutipBackendV2(seq, config=config)


@pytest.mark.parametrize("basis", ["ground-rydberg", "XY"])
def test_dmm_detuning_matches_global_detuning(basis):
    # On qubits of weight 1, a DMM reproduces a global detuning of the same
    # sign as the one it imposes
    in_xy = basis == "XY"
    channel = "mw_global" if in_xy else "rydberg_global"
    dmm_id = "dmm_1" if in_xy else "dmm_0"
    detuning = 6.0 if in_xy else -6.0

    reg = pulser.Register.from_coordinates(
        [(0.0, 0.0), (0.0, 8.0)], prefix="q"
    )
    det_map = reg.define_detuning_map({"q0": 1.0, "q1": 1.0})

    seq_dmm = pulser.Sequence(reg, pulser.MockDevice)
    seq_dmm.declare_channel("ch0", channel)
    seq_dmm.add(pulser.Pulse.ConstantPulse(400, 10, 0, 0), "ch0")
    seq_dmm.config_detuning_map(det_map, dmm_id)
    seq_dmm.add_dmm_detuning(pulser.ConstantWaveform(400, detuning), dmm_id)

    seq_global = pulser.Sequence(reg, pulser.MockDevice)
    seq_global.declare_channel("ch0", channel)
    seq_global.add(pulser.Pulse.ConstantPulse(400, 10, detuning, 0), "ch0")

    config = QutipConfig(
        noise_model=pulser.NoiseModel(),
        observables=[StateResult(evaluation_times=[1.0])],
    )
    state_dmm = QutipBackendV2(seq_dmm, config=config).run().state[-1]
    state_global = QutipBackendV2(seq_global, config=config).run().state[-1]
    assert state_dmm.overlap(state_global) == pytest.approx(1.0)


@pytest.mark.parametrize("modulation", [True, False])
def test_run_from_sequence_samples(modulation):
    seq = pulser.Sequence(
        pulser.Register.square(1, prefix="q"), pulser.AnalogDevice
    )
    seq.declare_channel("rydberg_global", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(1000, 1, 0, 0), "rydberg_global")

    config: QutipConfig | None = None
    if modulation:
        initial_state = QutipState.from_state_amplitudes(
            eigenstates=("r", "g"), amplitudes={"g": 1.0}
        )
        config = QutipConfig(
            with_modulation=modulation,
            observables=[StateResult()],
            initial_state=initial_state,
        )
    backend = QutipBackendV2(seq, config=config)

    results1 = backend.run()
    results2 = backend.run_from_sequence_samples(
        sample(
            seq,
            modulation=modulation,
            extended_duration=seq.get_duration(include_fall_time=modulation),
        ),
        seq.register,
        seq.device,
        config=config,
    )

    s1 = results1.final_state._state.full()
    s2 = results2.final_state._state.full()

    assert np.allclose(s1, s2, atol=0, rtol=1e-16)  # really the same


def test_pauli_string_expectation():
    reg = pulser.Register.from_coordinates(
        [(0, 0), (6, 0), (0, 8)], prefix="q"
    )
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(500, np.pi), -1.0, 0.3
        ),
        "ryd",
    )
    eval_times = [0.0, 0.3, 0.6, 1.0]
    # The qudit indices follow the order of the register's qubit IDs
    zxy = QutipConfig.operator_type.from_pauli_string(
        eigenstates=("r", "g"),
        n_qudits=len(seq.register.qubit_ids),
        paulis={0: "Z", 1: "X", 2: "Y"},
    )
    expectation = Expectation(
        zxy, evaluation_times=eval_times, tag_suffix="zxy"
    )
    state_res = StateResult(evaluation_times=eval_times)
    results = QutipBackendV2(
        seq, config=QutipConfig(observables=(expectation, state_res))
    ).run()

    result_times = results.get_result_times(expectation)
    assert len(result_times) == len(eval_times)
    qutip_op = qutip.tensor(qutip.sigmaz(), qutip.sigmax(), qutip.sigmay())
    for t in result_times:
        assert np.isclose(
            results.get_result(expectation, t),
            qutip.expect(qutip_op, results.get_result(state_res, t).to_qobj()),
        )
    # Not trivially zero at the end of the sequence
    assert not np.isclose(results.get_result(expectation, 1.0), 0.0)


@pytest.mark.parametrize("spacing", [10.0, 15.0])
@pytest.mark.parametrize(
    "magnetic_field, angular_factor",
    [
        pytest.param((0.0, 0.0, 1.0), 1.0, id="perpendicular"),
        pytest.param((1.0, 0.0, 0.0), -2.0, id="parallel"),
    ],
)
def test_two_atom_xy_exchange(
    spacing: float,
    magnetic_field: tuple[float, float, float],
    angular_factor: float,
) -> None:
    """Free XY evolution matches cos(Jt)|ud> - i sin(Jt)|du>."""
    assert pulser.devices.MockDevice.rydberg_level == 70
    duration_ns = 1000
    times = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
    register = pulser.Register({"q0": (0.0, 0.0), "q1": (spacing, 0.0)})
    seq = pulser.Sequence(register, pulser.devices.MockDevice)
    seq.declare_channel("mw", "mw_global")
    seq.set_magnetic_field(*magnetic_field)
    seq.add(pulser.Pulse.ConstantPulse(duration_ns, 0.0, 0.0, 0.0), "mw")
    initial = QutipState.from_state_amplitudes(
        eigenstates=("u", "d"), amplitudes={"ud": 1.0}
    )
    backend = QutipBackendV2(
        seq,
        config=QutipConfig(
            initial_state=initial,
            observables=[StateResult(evaluation_times=times)],
        ),
    )

    results = backend.run()

    for time in times:
        state = results.get_result("state", time)
        phase = (
            C3_LEVEL_70
            * angular_factor
            * (duration_ns / 1000)
            * time
            / spacing**3
        )
        expected = QutipState.from_state_amplitudes(
            eigenstates=("u", "d"),
            amplitudes={"ud": np.cos(phase), "du": -1j * np.sin(phase)},
        )
        # The relative phase distinguishes J from -J; populations alone do not.
        assert expected.overlap(state) == pytest.approx(1.0, abs=1e-6)


def test_run_from_sequence_samples_validates_options():
    seq = pulser.Sequence(
        pulser.Register({"q0": (0.0, 0.0)}), pulser.MockDevice
    )
    seq.declare_channel("ch", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantPulse(340, 0.0, 0.0, 0.0), "ch"
    )  # zero-amplitude start
    seq.add(
        pulser.Pulse.ConstantPulse(250, 4 * np.pi, 0.0, 0.0), "ch"
    )  # resonant pi pulse
    samples = pulser.sampler.sample(seq)

    config = QutipConfig(
        observables=[pulser.backend.Occupation(evaluation_times=[1.0])],
        noise_model=pulser.NoiseModel(
            amp_sigma=0.01
        ),  # without noise it doesn't trigger the code path
        n_trajectories=5,
    )

    p = QutipBackendV2.run_from_sequence_samples(
        samples, seq.register, seq.device, config=config
    ).occupation[-1][0]

    assert (
        p > 0.5
    )  # it should be close to 1 but random, the bug this tests would give 0


def test_qutip_config_extended_duration_fixes_modulation_window():
    reg = pulser.Register({"q0": (0.0, 0.0)})
    seq_low = pulser.Sequence(reg, AnalogDevice)
    seq_low.declare_channel("ch", "rydberg_global")
    seq_low.add(pulser.Pulse.ConstantPulse(200, 0.05, 0.0, 0.0), "ch")

    seq_high = pulser.Sequence(reg, AnalogDevice)
    seq_high.declare_channel("ch", "rydberg_global")
    seq_high.add(pulser.Pulse.ConstantPulse(200, 10.0, 0.0, 0.0), "ch")

    # Auto fall-time window varies with pulse amplitude when unpinned.
    assert seq_low.get_duration(include_fall_time=True) < (
        seq_high.get_duration(include_fall_time=True)
    )

    fixed_duration = 500
    config = QutipConfig(
        with_modulation=True,
        extended_duration=fixed_duration,
        observables=[StateResult(evaluation_times=[1.0])],
    )
    backend_low = QutipBackendV2(seq_low, config=config)
    backend_high = QutipBackendV2(seq_high, config=config)
    assert backend_low._sim_obj.total_duration_ns == fixed_duration
    assert backend_high._sim_obj.total_duration_ns == fixed_duration
    assert len(backend_low.run().state) == 1
    assert len(backend_high.run().state) == 1

    short_config = QutipConfig(
        with_modulation=True,
        extended_duration=100,
        observables=[StateResult(evaluation_times=[1.0])],
    )
    with pytest.raises(
        ValueError, match="Can't extend samples to a lower duration"
    ):
        QutipBackendV2(seq_low, config=short_config)

    # Truncation occurs between sequence duration and include_fall_time=True.
    seq_dur = seq_high.get_duration()
    fall_dur = seq_high.get_duration(include_fall_time=True)
    truncated_dur = (seq_dur + fall_dur) // 2
    assert seq_dur < truncated_dur < fall_dur
    trunc_config = QutipConfig(
        with_modulation=True,
        extended_duration=truncated_dur,
        observables=[StateResult(evaluation_times=[1.0])],
    )
    trunc_res = QutipBackendV2(seq_high, config=trunc_config).run()
    assert trunc_res.total_duration == truncated_dur
    assert trunc_res.get_result("state", 1.0) != (
        QutipBackendV2(
            seq_high,
            config=QutipConfig(
                with_modulation=True,
                extended_duration=fall_dur,
                observables=[StateResult(evaluation_times=[1.0])],
            ),
        )
        .run()
        .get_result("state", 1.0)
    )


def test_run_from_sequence_samples_extended_duration():
    reg = pulser.Register({"q0": (0.0, 0.0)})
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ch", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(200, 10.0, 0.0, 0.0), "ch")

    config = QutipConfig(
        extended_duration=500,
        observables=[StateResult(evaluation_times=[0.5])],
    )
    res_seq = QutipBackendV2(seq, config=config).run()
    res_samples = QutipBackendV2.run_from_sequence_samples(
        sample(seq), reg, pulser.MockDevice, config=config
    )
    assert res_seq.total_duration == 500
    assert res_samples.total_duration == 500
    assert res_samples.get_result("state", 0.5).probabilities()[
        "r"
    ] == pytest.approx(res_seq.get_result("state", 0.5).probabilities()["r"])

    with pytest.raises(
        ValueError, match="Can't extend samples to a lower duration"
    ):
        QutipBackendV2.run_from_sequence_samples(
            sample(seq),
            reg,
            pulser.MockDevice,
            config=QutipConfig(
                extended_duration=100,
                observables=[StateResult(evaluation_times=[1.0])],
            ),
        )
