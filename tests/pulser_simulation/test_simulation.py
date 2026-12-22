# Copyright 2020 Pulser Development Team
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

import dataclasses
import re
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import qutip
from tests.constants import C3_LEVEL_70

import pulser_simulation.simulation as sim_module
from pulser import Pulse, Register, Sequence
from pulser.backend.default_observables import StateResult
from pulser.channels.eom import RydbergBeam
from pulser.devices import AnalogDevice, DigitalAnalogDevice, MockDevice
from pulser.noise_model import _LEGACY_DEFAULTS, NoiseModel
from pulser.register.register_layout import RegisterLayout
from pulser.sampler import sampler
from pulser.waveforms import BlackmanWaveform, ConstantWaveform, RampWaveform
from pulser_simulation import QutipEmulator, SimConfig
from pulser_simulation.qutip_backend import QutipBackendV2
from pulser_simulation.qutip_config import QutipConfig
from pulser_simulation.simresults import CoherentResults, NoisyResults
from pulser_simulation.simulation import (
    Solver,
    _has_stochastic_noise,
    _state_prep_in_initial_state,
)


@pytest.fixture
def reg():
    q_dict = {
        "control1": np.array([-4.0, 0.0]),
        "target": np.array([0.0, 4.0]),
        "control2": np.array([4.0, 0.0]),
    }
    return Register(q_dict)


duration = 1000
pi_pulse = Pulse.ConstantDetuning(BlackmanWaveform(duration, np.pi), 0.0, 0)
twopi_pulse = Pulse.ConstantDetuning(
    BlackmanWaveform(duration, 2 * np.pi), 0.0, 0
)
pi_Y_pulse = Pulse.ConstantDetuning(
    BlackmanWaveform(duration, np.pi), 0.0, -np.pi / 2
)


@pytest.fixture
def seq_digital(reg):
    seq = Sequence(reg, DigitalAnalogDevice)
    # Declare Channels
    seq.declare_channel("raman", "raman_local", "control1")

    # Prepare state 'hhh':
    seq.add(pi_Y_pulse, "raman")
    seq.target("target", "raman")
    seq.add(pi_Y_pulse, "raman")
    seq.target("control2", "raman")
    seq.add(pi_Y_pulse, "raman")
    return seq


@pytest.fixture
def seq(seq_digital):
    # Write CCZ sequence:
    with pytest.warns(
        UserWarning, match="Building a non-parametrized sequence"
    ):
        seq = seq_digital.build()
    seq.declare_channel("ryd", "rydberg_local", "control1")
    seq.add(pi_pulse, "ryd", protocol="wait-for-all")
    seq.target("control2", "ryd")
    seq.add(pi_pulse, "ryd")
    seq.target("target", "ryd")
    seq.add(twopi_pulse, "ryd")
    seq.target("control2", "ryd")
    seq.add(pi_pulse, "ryd")
    seq.target("control1", "ryd")
    seq.add(pi_pulse, "ryd")

    # Add a ConstantWaveform part to testout the drawing procedure
    seq.add(Pulse.ConstantPulse(duration, 1, 0, 0), "ryd")
    return seq


@pytest.fixture
def matrices():
    pauli = {}
    pauli["I"] = qutip.qeye(2)
    pauli["X"] = qutip.sigmax()
    pauli["Y"] = qutip.sigmay()
    pauli["Z"] = qutip.sigmaz()
    pauli["I3"] = qutip.qeye(3)
    pauli["Z3"] = qutip.Qobj([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
    return pauli


def test_initialization_and_construction_of_hamiltonian(
    seq, mod_device, helpers
):
    fake_sequence = {"pulse1": "fake", "pulse2": "fake"}
    with pytest.raises(
        TypeError,
        match=re.escape(
            "'sequence' must be an instance of 'Sequence', not <class 'dict'>."
            " Got {'pulse1': 'fake', 'pulse2': 'fake'}."
        ),
    ):
        QutipEmulator.from_sequence(fake_sequence)
    with pytest.raises(
        TypeError,
        match=re.escape(
            "The provided samples must be an instance of 'SequenceSamples', "
            "not <class 'dict'>. Got {'pulse1': 'fake', 'pulse2': 'fake'}."
        ),
    ):
        QutipEmulator(
            fake_sequence, Register.square(2, prefix="q"), mod_device
        )
    # Simulation cannot be run on a register not defining "control1"
    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "The ids of qubits targeted by Local channel 'raman' must be "
                "defined in the register; Channel targets "
            )
            + helpers.any_order_set("target", "control1", "control2")
            + re.escape(
                ". Among them, {'control1'} not in ['target', 'control2']."
            )
        ),
    ):
        QutipEmulator(
            sampler.sample(seq),
            Register(
                {
                    "target": np.array([0.0, 0.0]),
                    "control2": np.array([1.0, 0.0]),
                }
            ),
            MockDevice,
        )
    with pytest.deprecated_call():
        _config = SimConfig()
    with pytest.raises(
        ValueError, match="'noise_model' and 'config' cannot both be provided"
    ):
        QutipEmulator.from_sequence(
            seq, config=_config, noise_model=NoiseModel()
        )

    with pytest.raises(
        ValueError,
        match="'n_trajectories' must be defined when the NoiseModel contains"
        " stochastic noise",
    ):
        QutipEmulator.from_sequence(seq, noise_model=NoiseModel(amp_sigma=0.1))

    sim = QutipEmulator.from_sequence(seq, sampling_rate=0.011)
    sampled_seq = sampler.sample(seq)
    ext_sampled_seq = sampled_seq.extend_duration(sampled_seq.max_duration + 1)
    assert np.all(
        [
            np.equal(
                sim.samples_obj.channel_samples[ch].amp,
                ext_sampled_seq.channel_samples[ch].amp,
            )
            for ch in sampled_seq.channels
        ]
    )
    assert np.all(
        [
            np.equal(
                sim.samples_obj.channel_samples[ch].det,
                ext_sampled_seq.channel_samples[ch].det,
            )
            for ch in sampled_seq.channels
        ]
    )
    assert np.all(
        [
            np.equal(
                sim.samples_obj.channel_samples[ch].phase,
                ext_sampled_seq.channel_samples[ch].phase,
            )
            for ch in sampled_seq.channels
        ]
    )
    assert Register(
        sim._current_hamiltonian.noise_trajectory.register.qubits
    ) == Register(seq.qubit_info)
    assert sim._current_hamiltonian.n_qudits == len(seq.qubit_info)
    assert sim._tot_duration == 9000  # seq has 9 pulses of 1µs
    assert sim._current_hamiltonian._qid_index == {
        "control1": 0,
        "target": 1,
        "control2": 2,
    }

    with pytest.raises(
        ValueError,
        match=re.escape(
            "'sampling_rate' is too small; 0.0001 on a 9000 ns sequence gives "
            "0 data points, at least 4 are needed."
        ),
    ):
        QutipEmulator.from_sequence(seq, sampling_rate=0.0001)
    with pytest.raises(ValueError, match="`sampling_rate`"):
        QutipEmulator.from_sequence(seq, sampling_rate=5)
    with pytest.raises(ValueError, match="`sampling_rate`"):
        QutipEmulator.from_sequence(seq, sampling_rate=-1)

    assert sim._sampling_rate == 0.011
    assert len(sim.sampling_times) == int(
        sim._sampling_rate * sim._tot_duration
    )

    assert isinstance(sim._current_hamiltonian._hamiltonian, qutip.QobjEvo)
    assert (
        sim._current_hamiltonian._hamiltonian(0).dtype == qutip.core.data.CSR
    )

    assert not seq.is_parametrized()
    with pytest.warns(UserWarning, match="returns a copy of itself"):
        seq_copy = seq.build()  # Take a copy of the sequence
    x = seq_copy.declare_variable("x")
    seq_copy.add(Pulse.ConstantPulse(x, 1, 0, 0), "ryd")
    assert seq_copy.is_parametrized()
    with pytest.raises(ValueError, match="needs to be built"):
        QutipEmulator.from_sequence(seq_copy)

    layout = RegisterLayout([[0, 0], [10, 10]])
    mapp_reg = layout.make_mappable_register(1)
    seq_ = Sequence(mapp_reg, DigitalAnalogDevice)
    assert seq_.is_register_mappable() and not seq_.is_parametrized()
    with pytest.raises(ValueError, match="needs to be built"):
        QutipEmulator.from_sequence(seq_)


def test_extraction_of_sequences(seq):
    sim = QutipEmulator.from_sequence(seq)
    for channel in seq.declared_channels:
        addr = seq.declared_channels[channel].addressing
        basis = seq.declared_channels[channel].basis

        assert addr == "Local"
        for slot in seq._schedule[channel]:
            if isinstance(slot.type, Pulse):
                for qubit in slot.targets:  # TO DO: multiaddressing??
                    samples = (
                        sim._current_hamiltonian.samples.to_nested_dict()[
                            addr
                        ][basis][qubit]
                    )
                    assert np.all(
                        samples["amp"][slot.ti : slot.tf]
                        == slot.type.amplitude.samples
                    )
                    assert np.all(
                        samples["det"][slot.ti : slot.tf]
                        == slot.type.detuning.samples
                    )
                    assert np.all(
                        samples["phase"][slot.ti : slot.tf] == slot.type.phase
                    )


@pytest.mark.parametrize("leakage", [False, True])
def test_building_basis_and_projection_operators(
    seq, reg, leakage, matrices, helpers
):
    # All three levels:
    def _noise_model(dim):
        return (
            NoiseModel(
                with_leakage=True,
                eff_noise_opers=[np.eye(dim)],
                eff_noise_rates=[0.0],
            )
            if leakage
            else NoiseModel()
        )

    dim = 3 + leakage
    sim = QutipEmulator.from_sequence(
        seq, sampling_rate=0.01, noise_model=_noise_model(dim)
    )
    assert sim.basis_name == "all" + ("_with_error" if leakage else "")
    assert sim.dim == dim
    basis_dict = {
        "r": qutip.basis(dim, 0),
        "g": qutip.basis(dim, 1),
        "h": qutip.basis(dim, 2),
    }
    if leakage:
        basis_dict["x"] = qutip.basis(dim, 3)
    assert sim.basis == basis_dict
    assert (
        sim._current_hamiltonian.op_matrix["sigma_rr"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim._current_hamiltonian.op_matrix["sigma_gr"]
        == qutip.basis(dim, 1) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim._current_hamiltonian.op_matrix["sigma_hg"]
        == qutip.basis(dim, 2) * qutip.basis(dim, 1).dag()
    )
    if leakage:
        assert (
            sim._current_hamiltonian.op_matrix["sigma_xr"]
            == qutip.basis(dim, 3) * qutip.basis(dim, 0).dag()
        )
    # Check local operator building method:
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Duplicate atom ids in argument list; ['target'] appear more than "
            "once in ['target', 'target']."
        ),
    ):
        sim.build_operator([("sigma_gg", ["target", "target"])])
    with pytest.raises(ValueError, match="not a valid operator"):
        sim.build_operator([("wrong", ["target"])])
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Invalid qubit names; ['wrong'] not in ['control1', 'target', "
            "'control2']."
        ),
    ):
        sim.build_operator([("sigma_gg", ["wrong"])])

    # Check building operator with one operator
    op_standard = sim.build_operator([("sigma_gg", ["target"])])
    op_one = sim.build_operator(("sigma_gg", ["target"]))
    assert (op_standard - op_one).to("dense").norm() < 1e-10

    # Global ground-rydberg
    seq2 = Sequence(reg, DigitalAnalogDevice)
    seq2.declare_channel("global", "rydberg_global")
    pi_pls = Pulse.ConstantDetuning(BlackmanWaveform(1000, np.pi), 0.0, 0)
    seq2.add(pi_pls, "global")
    dim = 2 + leakage
    sim2 = QutipEmulator.from_sequence(
        seq2, sampling_rate=0.01, noise_model=_noise_model(dim)
    )
    assert sim2.basis_name == "ground-rydberg" + (
        "_with_error" if leakage else ""
    )
    assert sim2.dim == dim
    basis_dict = {"r": qutip.basis(dim, 0), "g": qutip.basis(dim, 1)}
    if leakage:
        basis_dict["x"] = qutip.basis(dim, 2)
    assert sim2.basis == basis_dict
    assert (
        sim2._current_hamiltonian.op_matrix["sigma_rr"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim2._current_hamiltonian.op_matrix["sigma_gr"]
        == qutip.basis(dim, 1) * qutip.basis(dim, 0).dag()
    )
    if leakage:
        assert (
            sim2._current_hamiltonian.op_matrix["sigma_xr"]
            == qutip.basis(dim, 2) * qutip.basis(dim, 0).dag()
        )
    # Digital
    seq2b = Sequence(reg, DigitalAnalogDevice)
    seq2b.declare_channel("local", "raman_local", "target")
    seq2b.add(pi_pls, "local")
    sim2b = QutipEmulator.from_sequence(
        seq2b, sampling_rate=0.01, noise_model=_noise_model(dim)
    )
    assert sim2b.basis_name == "digital" + ("_with_error" if leakage else "")
    assert sim2b.dim == dim
    basis_dict = {"g": qutip.basis(dim, 0), "h": qutip.basis(dim, 1)}
    if leakage:
        basis_dict["x"] = qutip.basis(dim, 2)
    assert sim2b.basis == basis_dict
    assert (
        sim2b._current_hamiltonian.op_matrix["sigma_gg"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim2b._current_hamiltonian.op_matrix["sigma_hg"]
        == qutip.basis(dim, 1) * qutip.basis(dim, 0).dag()
    )
    if leakage:
        assert (
            sim2b._current_hamiltonian.op_matrix["sigma_xh"]
            == qutip.basis(dim, 2) * qutip.basis(dim, 1).dag()
        )

    # Local ground-rydberg
    seq2c = Sequence(reg, DigitalAnalogDevice)
    seq2c.declare_channel("local_ryd", "rydberg_local", "target")
    seq2c.add(pi_pls, "local_ryd")
    sim2c = QutipEmulator.from_sequence(
        seq2c, sampling_rate=0.01, noise_model=_noise_model(dim)
    )
    assert sim2c.basis_name == "ground-rydberg" + (
        "_with_error" if leakage else ""
    )
    assert sim2c.dim == dim
    basis_dict = {"r": qutip.basis(dim, 0), "g": qutip.basis(dim, 1)}
    if leakage:
        basis_dict["x"] = qutip.basis(dim, 2)
    assert sim2c.basis == basis_dict
    assert (
        sim2c._current_hamiltonian.op_matrix["sigma_rr"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim2c._current_hamiltonian.op_matrix["sigma_gr"]
        == qutip.basis(dim, 1) * qutip.basis(dim, 0).dag()
    )
    if leakage:
        assert (
            sim2c._current_hamiltonian.op_matrix["sigma_xg"]
            == qutip.basis(dim, 2) * qutip.basis(dim, 1).dag()
        )
    # Global XY
    seq2 = Sequence(reg, MockDevice)
    seq2.declare_channel("global", "mw_global")
    seq2.add(pi_pls, "global")
    # seq2 cannot be run on DigitalAnalogDevice because it does not support mw
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Bases used in samples must be supported by the device; samples "
            "use ['XY'], but ['XY'] are not supported by device "
            "'DigitalAnalogDevice', which supports "
        )
        + helpers.any_order_list("ground-rydberg", "digital")
        + re.escape("."),
    ):
        QutipEmulator(sampler.sample(seq2), seq2.register, DigitalAnalogDevice)
    sim2 = QutipEmulator.from_sequence(
        seq2, sampling_rate=0.01, noise_model=_noise_model(dim)
    )
    assert sim2.basis_name == "XY" + ("_with_error" if leakage else "")
    assert sim2.dim == dim
    basis_dict = {"u": qutip.basis(dim, 0), "d": qutip.basis(dim, 1)}
    if leakage:
        basis_dict["x"] = qutip.basis(dim, 2)
    assert sim2.basis == basis_dict
    assert (
        sim2._current_hamiltonian.op_matrix["sigma_uu"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim2._current_hamiltonian.op_matrix["sigma_du"]
        == qutip.basis(dim, 1) * qutip.basis(dim, 0).dag()
    )
    assert (
        sim2._current_hamiltonian.op_matrix["sigma_ud"]
        == qutip.basis(dim, 0) * qutip.basis(dim, 1).dag()
    )
    if leakage:
        assert (
            sim2._current_hamiltonian.op_matrix["sigma_ux"]
            == qutip.basis(dim, 0) * qutip.basis(dim, 2).dag()
        )


def test_empty_sequences(reg):
    seq = Sequence(reg, MockDevice)
    with pytest.raises(ValueError, match="no declared channels"):
        QutipEmulator.from_sequence(seq)
    seq.declare_channel("ch0", "mw_global")
    with pytest.raises(ValueError, match="No instructions given"):
        QutipEmulator.from_sequence(seq)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "SequenceSamples is empty; none of its channels ['ch0'] have any "
            "samples."
        ),
    ):
        QutipEmulator(sampler.sample(seq), seq.register, seq.device)

    seq = Sequence(reg, MockDevice)
    seq.declare_channel("test", "raman_local", "target")
    seq.declare_channel("test2", "rydberg_global")
    with pytest.raises(ValueError, match="No instructions given"):
        QutipEmulator.from_sequence(seq)

    seq.delay(100, "test")
    emu = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(
            samples_per_run=1,
            state_prep_error=0.005,
            p_false_pos=0.01,
            p_false_neg=0.05,
        ),
        n_trajectories=15,
    )
    assert not emu._current_hamiltonian.samples.to_nested_dict()["Global"]
    for basis in emu._current_hamiltonian.samples.to_nested_dict()["Local"]:
        for q in emu._current_hamiltonian.samples.to_nested_dict()["Local"][
            basis
        ]:
            for (
                qty_values
            ) in emu._current_hamiltonian.samples.to_nested_dict()["Local"][
                basis
            ][
                q
            ].values():
                np.testing.assert_equal(qty_values, 0)


def test_get_hamiltonian():
    simple_reg = Register.from_coordinates([[10, 0], [0, 0]], prefix="atom")
    detun = 1.0
    rise = Pulse.ConstantDetuning(RampWaveform(1500, 0.0, 2.0), detun, 0.0)
    simple_seq = Sequence(simple_reg, DigitalAnalogDevice)
    simple_seq.declare_channel("ising", "rydberg_global")
    simple_seq.add(rise, "ising")

    simple_sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.01)
    with pytest.raises(ValueError, match="less than or equal to"):
        simple_sim.get_hamiltonian(1650)
    with pytest.raises(ValueError, match="greater than or equal to"):
        simple_sim.get_hamiltonian(-10)
    # Constant detuning, so |rr><rr| term is C_6/r^6 - 2*detuning for any time
    simple_ham = simple_sim.get_hamiltonian(143)
    assert np.isclose(
        simple_ham[0, 0],
        DigitalAnalogDevice.interaction_coeff / 10**6 - 2 * detun,
    )

    np.random.seed(123)
    simple_sim_noise = QutipEmulator.from_sequence(
        simple_seq,
        noise_model=NoiseModel(samples_per_run=1, temperature=20000),
        n_trajectories=15,
    )
    simple_ham_noise = simple_sim_noise.get_hamiltonian(144)
    np.testing.assert_allclose(
        simple_ham_noise.full(),
        np.array(
            [
                [
                    4.47984523 + 0.0j,
                    0.09606404 + 0.0j,
                    0.09606404 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.09606404 + 0.0j,
                    12.03082372 + 0.0j,
                    0.0 + 0.0j,
                    0.09606404 + 0.0j,
                ],
                [
                    0.09606404 + 0.0j,
                    0.0 + 0.0j,
                    -12.97113702 + 0.0j,
                    0.09606404 + 0.0j,
                ],
                [0.0 + 0.0j, 0.09606404 + 0.0j, 0.09606404 + 0.0j, 0.0 + 0.0j],
            ]
        ),
    )

    simple_ham_noiseless = simple_sim_noise.get_hamiltonian(
        144, noiseless=True
    )
    simple_ham_noiseless_expected = QutipEmulator.from_sequence(
        simple_seq
    ).get_hamiltonian(144)
    np.testing.assert_allclose(
        simple_ham_noiseless.full(), simple_ham_noiseless_expected.full()
    )

    np.random.seed(456)
    simple_sim_noise = QutipEmulator.from_sequence(
        simple_seq,
        noise_model=NoiseModel(
            samples_per_run=1,
            temperature=50.0,
            trap_depth=150.0,
            trap_waist=1.0,
        ),
        n_trajectories=1,
    )
    simple_ham_noise = simple_sim_noise.get_hamiltonian(144)

    np.testing.assert_allclose(
        simple_ham_noise.full(),
        np.array(
            [
                [
                    4.92294305 + 0.0j,
                    0.09606404 + 0.0j,
                    0.09606404 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.09606404 + 0.0j,
                    -0.59902269 + 0.0j,
                    0.0 + 0.0j,
                    0.09606404 + 0.0j,
                ],
                [
                    0.09606404 + 0.0j,
                    0.0 + 0.0j,
                    -0.70099956 + 0.0j,
                    0.09606404 + 0.0j,
                ],
                [0.0 + 0.0j, 0.09606404 + 0.0j, 0.09606404 + 0.0j, 0.0 + 0.0j],
            ]
        ),
    )

    simple_ham_noiseless = simple_sim_noise.get_hamiltonian(
        144, noiseless=True
    )
    simple_ham_noiseless_expected = QutipEmulator.from_sequence(
        simple_seq
    ).get_hamiltonian(144)
    np.testing.assert_allclose(
        simple_ham_noiseless.full(), simple_ham_noiseless_expected.full()
    )


def test_get_hamiltonian_c6_value():
    """Regression test for the C_6 value used in the Ising Hamiltonian.

    The expected value here is a number from C6_coeffs.json entry for
    MockDevice's Rydberg level (70).
    """
    assert MockDevice.rydberg_level == 70
    c6_level_70 = 5420158.53

    simple_reg = Register.from_coordinates([[10, 0], [0, 0]], prefix="atom")
    detun = 1.0
    rise = Pulse.ConstantDetuning(RampWaveform(1500, 0.0, 2.0), detun, 0.0)
    simple_seq = Sequence(simple_reg, MockDevice)
    simple_seq.declare_channel("ising", "rydberg_global")
    simple_seq.add(rise, "ising")

    simple_sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.01)
    simple_ham = simple_sim.get_hamiltonian(143)
    # |rr><rr| term is C_6/r^6 - 2*detuning, with r = 10 µm
    assert np.isclose(simple_ham[0, 0], c6_level_70 / 10**6 - 2 * detun)


def test_single_atom_simulation():
    one_reg = Register.from_coordinates([(0, 0)], prefix="atom")
    one_seq = Sequence(one_reg, DigitalAnalogDevice)
    one_seq.declare_channel("ch0", "rydberg_global")
    one_seq.add(
        Pulse.ConstantDetuning(ConstantWaveform(16, 1.0), 1.0, 0), "ch0"
    )
    one_sim = QutipEmulator.from_sequence(one_seq)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        one_res = one_sim.run()
        assert one_res._size == one_sim._current_hamiltonian.n_qudits
        one_sim = QutipEmulator.from_sequence(
            one_seq, evaluation_times="Minimal"
        )
        one_resb = one_sim.run()
    assert one_resb._size == one_sim._current_hamiltonian.n_qudits


def test_add_max_step_and_delays():
    reg = Register.from_coordinates([(0, 0)], prefix="q")
    seq = Sequence(reg, DigitalAnalogDevice)
    seq.declare_channel("ch", "rydberg_global")
    seq.delay(1500, "ch")
    seq.add(Pulse.ConstantDetuning(BlackmanWaveform(600, np.pi), 0, 0), "ch")
    seq.delay(2000, "ch")
    seq.add(
        Pulse.ConstantDetuning(BlackmanWaveform(600, np.pi / 2), 0, 0), "ch"
    )
    sim = QutipEmulator.from_sequence(seq)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res_large_max_step = sim.run(max_step=1)
        res_auto_max_step = sim.run()
    r = qutip.basis(2, 0)
    occ_large = res_large_max_step.expect([r.proj()])[0]
    occ_auto = res_auto_max_step.expect([r.proj()])[0]
    assert np.isclose(occ_large[-1], 0, 1e-4)
    assert np.isclose(occ_auto[-1], 0.5, 1e-4)


def test_run(seq, patch_plt_show):
    sim = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=NoiseModel(p_false_pos=0.01, p_false_neg=0.05),
    )
    with patch("matplotlib.pyplot.savefig"):
        sim.draw(draw_phase_area=True, fig_name="my_fig.pdf")
    bad_initial = np.array([1.0])
    good_initial_array = np.r_[
        1, np.zeros(sim.dim**sim._current_hamiltonian.n_qudits - 1)
    ]
    good_initial_qobj = qutip.tensor(
        [
            qutip.basis(sim.dim, 0)
            for _ in range(sim._current_hamiltonian.n_qudits)
        ]
    )
    good_initial_qobj_no_dims = qutip.basis(
        sim.dim**sim._current_hamiltonian.n_qudits, 2
    )

    with pytest.raises(
        ValueError, match="Incompatible shape of initial state"
    ):
        sim.set_initial_state(bad_initial)

    with pytest.raises(
        ValueError, match="Incompatible shape of initial state"
    ):
        sim.set_initial_state(qutip.Qobj(bad_initial))

    sim.set_initial_state(good_initial_array)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run()
        sim.set_initial_state(good_initial_qobj)
        sim.run()
        sim.set_initial_state(good_initial_qobj_no_dims)
        sim.run()
    seq.measure("ground-rydberg")
    sim = QutipEmulator.from_sequence(seq, sampling_rate=0.01)
    sim.set_initial_state(good_initial_qobj_no_dims)

    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run()
    assert sim.samples_obj._measurement == "ground-rydberg"

    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run(progress_bar=True)
        sim.run(progress_bar=False)
        sim.run(progress_bar=None)
        with pytest.raises(
            ValueError,
            match=re.escape(
                "'progress_bar' must be a bool, not <class 'int'>. Got 1."
            ),
        ):
            sim.run(progress_bar=1)

    sim = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=NoiseModel(samples_per_run=1, state_prep_error=0.1),
        n_trajectories=1,
    )
    sim.set_initial_state(good_initial_qobj_no_dims)
    with pytest.raises(
        NotImplementedError,
        match="Can't combine state preparation errors with an initial state "
        "different from the ground.",
    ):
        with pytest.warns(
            DeprecationWarning,
            match="QutipEmulator is deprecated as of pulser 1.9",
        ):
            sim.run()


def test_eval_times(seq):
    with pytest.raises(
        ValueError,
        match=re.escape(
            "'evaluation_times' float must be between 0 and 1; got 3.0."
        ),
    ):
        sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
        sim.set_evaluation_times(3.0)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Wrong evaluation time label; got 123. It should be `Full`, "
            "`Minimal`, an array of times or a float between 0 and 1."
        ),
    ):
        sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
        sim.set_evaluation_times(123)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Wrong evaluation time label; got 'Best'. It should be `Full`, "
            "`Minimal`, an array of times or a float between 0 and 1."
        ),
    ):
        sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
        sim.set_evaluation_times("Best")

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Provided evaluation-time list contains negative values; got "
            "[-1.0]."
        ),
    ):
        sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
        sim.set_evaluation_times([-1, 0, sim.sampling_times[-2]])

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Provided evaluation-time list extends further than the sequence "
            "duration; got a maximum of 19.0 µs for a 9.0 µs sequence."
        ),
    ):
        sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
        sim.set_evaluation_times([0, sim.sampling_times[-1] + 10])

    sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
    sim.set_evaluation_times("Full")
    assert sim._eval_times_instruction == "Full"
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        sim.sampling_times,
    )

    sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
    sim.set_evaluation_times("Minimal")
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        np.array([sim.sampling_times[0], sim._tot_duration / 1000]),
    )

    sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
    sim.set_evaluation_times(
        [
            0,
            sim.sampling_times[-3],
            sim._tot_duration / 1000,
        ]
    )
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        np.array([0, sim.sampling_times[-3], sim._tot_duration / 1000]),
    )

    sim.set_evaluation_times([])
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        np.array([0, sim._tot_duration / 1000]),
    )

    sim.set_evaluation_times(0.0001)
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        np.array([0, sim._tot_duration / 1000]),
    )

    sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
    sim.set_evaluation_times([sim.sampling_times[-10], sim.sampling_times[-3]])
    np.testing.assert_almost_equal(
        sim._eval_times_array,
        np.array(
            [
                0,
                sim.sampling_times[-10],
                sim.sampling_times[-3],
                sim._tot_duration / 1000,
            ]
        ),
    )

    sim = QutipEmulator.from_sequence(seq, sampling_rate=1.0)
    sim.set_evaluation_times(0.4)
    np.testing.assert_almost_equal(
        sim.sampling_times[
            np.linspace(
                0,
                len(sim.sampling_times) - 1,
                int(0.4 * len(sim.sampling_times)),
                dtype=int,
            )
        ],
        sim._eval_times_array,
    )


@pytest.mark.filterwarnings(
    "ignore:.*'NoiseModel.runs' is deprecated:DeprecationWarning"
)
@pytest.mark.filterwarnings(
    "ignore:Supplying a 'SimConfig' to QutipEmulator:DeprecationWarning"
)
@pytest.mark.filterwarnings(
    "ignore:'SimConfig' has been deprecated:DeprecationWarning"
)
@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_config(matrices):
    np.random.seed(123)
    reg = Register.from_coordinates([(0, 0), (0, 5)], prefix="q")
    seq = Sequence(reg, DigitalAnalogDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 2500
    pulse = Pulse.ConstantPulse(duration, np.pi, 0.0 * 2 * np.pi, 0)
    seq.add(pulse, "ch0")
    config = SimConfig(noise="SPAM")
    with pytest.deprecated_call(
        match="Supplying a 'SimConfig' to QutipEmulator"
    ):
        sim = QutipEmulator.from_sequence(seq, config=config)
    sim.reset_config()
    assert sim.config == SimConfig()
    sim.show_config()
    with pytest.raises(ValueError, match="not a valid"):
        sim.set_config("bad_config")
    clean_ham = sim.get_hamiltonian(123)
    new_cfg = SimConfig(noise="doppler", temperature=10000)
    with pytest.deprecated_call(
        match="Supplying a 'SimConfig' to QutipEmulator"
    ):
        sim.set_config(new_cfg)
    assert sim.config == new_cfg
    noisy_ham = sim.get_hamiltonian(123)
    assert (
        noisy_ham[0, 0] != clean_ham[0, 0]
        and noisy_ham[3, 3] == clean_ham[3, 3]
    )
    sim.set_config(SimConfig(noise="amplitude"))
    noisy_amp_ham = sim.get_hamiltonian(123)
    assert (
        noisy_amp_ham[0, 0] == clean_ham[0, 0]
        and noisy_amp_ham[0, 1] != clean_ham[0, 1]
    )
    assert sim._initial_state == qutip.tensor(
        *(qutip.basis(2, 1) for _ in range(2))
    )
    # Currently in ground state => initial state is extended without warning
    sim.set_config(
        SimConfig(
            noise=("leakage", "eff_noise"),
            eff_noise_opers=[matrices["Z3"]],
            eff_noise_rates=[0.1],
        )
    )
    assert sim._initial_state == qutip.tensor(
        *(qutip.basis(3, 1) for _ in range(2))
    )
    # Otherwise initial state is set to ground-state
    sim.set_initial_state(qutip.tensor(*(qutip.basis(3, 0) for _ in range(2))))
    with pytest.warns(
        UserWarning,
        match="Current initial state's dimension does not match new dim",
    ):
        sim.set_config(SimConfig(noise="SPAM", eta=0.5))
    assert sim._initial_state == qutip.tensor(
        *(qutip.basis(2, 1) for _ in range(2))
    )


@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_noise(capfd, seq, matrices):
    np.random.seed(3)
    sim2 = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=NoiseModel(
            samples_per_run=5,
            p_false_pos=0.01,
            p_false_neg=0.05,
            state_prep_error=0.9,
        ),
        n_trajectories=15,
    )
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "'SampledResult.get_samples()' resamples a sampling distribution"
        ),
    ):
        with pytest.warns(
            DeprecationWarning,
            match="QutipEmulator is deprecated as of pulser 1.9",
        ):
            assert sim2.run(
                print_progress=True
            ).sample_final_state() == Counter(
                {"000": 824, "100": 41, "101": 57, "001": 63, "010": 15}
            )
    out, _ = capfd.readouterr()
    assert out.rstrip("\n").split("\n") == [
        "Emulating Trajectories [1 - 13]/15",
        "Emulating Trajectory 14/15",
        "Emulating Trajectory 15/15",
    ]
    with pytest.raises(NotImplementedError, match="Cannot include"):
        QutipEmulator.from_sequence(
            seq, noise_model=NoiseModel(depolarizing_rate=0.05)
        )
    assert sim2._current_hamiltonian.samples.to_nested_dict()["Global"] == {}
    assert any(
        sim2._hamiltonian_data.noise_trajectories[
            0
        ].trajectory.bad_atoms.values()
    )
    for basis in ("ground-rydberg", "digital"):
        for t in sim2._hamiltonian_data.noise_trajectories[
            0
        ].trajectory.bad_atoms:
            if not sim2._hamiltonian_data.noise_trajectories[
                0
            ].trajectory.bad_atoms[t]:
                continue
            for qty in ("amp", "det", "phase"):
                samples = (
                    sim2._hamiltonian_data.noisy_samples.__next__().samples
                )
                assert np.all(
                    samples.to_nested_dict()["Local"][basis][t][qty] == 0.0
                )


@pytest.mark.filterwarnings(
    "ignore:'SimConfig' has been deprecated:DeprecationWarning"
)
@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_noise_with_zero_epsilons(seq, matrices):
    np.random.seed(3)
    sim = QutipEmulator.from_sequence(seq, sampling_rate=0.01)

    sim2 = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=SimConfig(
            noise=("SPAM"), eta=0.0, epsilon=0.0, epsilon_prime=0.0
        ).to_noise_model(),
    )
    assert sim2.config.noise == ()

    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        assert (
            sim.run().sample_final_state() == sim2.run().sample_final_state()
        )


def test_no_lindblad_noise_on_bad_atoms():
    np.random.seed(123)
    reg = Register.from_coordinates([(0, 0), (20, 0)], prefix="q")
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    # No drive: only the depolarizing noise can excite the atoms
    seq.add(Pulse.ConstantPulse(2000, 0.0, 0.0, 0.0), "ch0")

    sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(
            state_prep_error=0.5,
            depolarizing_rate=5.0,
        ),
        n_trajectories=10,
    )
    trajs = sim._hamiltonian_data.noise_trajectories
    assert any(any(t.bad_atoms.values()) for t, _ in trajs)
    for ham, _ in sim._hamiltonians:
        n_good = sum(not b for b in ham.noise_trajectory.bad_atoms.values())
        # 3 collapse operators (X, Y, Z) per good atom only
        assert len(ham._collapse_ops) == 3 * n_good

    # When all atoms are bad, they stay in the ground state
    sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(
            state_prep_error=0.999,
            depolarizing_rate=5.0,
            p_false_pos=0.0,
            p_false_neg=0.0,
        ),
        n_trajectories=50,
    )
    assert all(
        all(t.bad_atoms.values())
        for t, _ in sim._hamiltonian_data.noise_trajectories
    )
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        res = sim.run()
    assert set(res.results[-1]) == {"00"}


@pytest.mark.parametrize(
    "noise, result, n_collapse_ops",
    [
        (("dephasing",), {"0": 572, "1": 428}, 1),
        (("relaxation",), {"0": 572, "1": 428}, 1),
        (("eff_noise",), {"0": 572, "1": 428}, 1),
        (("depolarizing",), {"0": 561, "1": 439}, 3),
        (("dephasing", "depolarizing", "relaxation"), {"0": 562, "1": 438}, 5),
        (("eff_noise", "dephasing"), {"0": 573, "1": 427}, 2),
        (("eff_noise", "leakage"), {"0": 572, "1": 428}, 1),
    ],
)
def test_noises_rydberg(matrices, noise, result, n_collapse_ops):
    np.random.seed(123)
    reg = Register.from_coordinates([(0, 0)], prefix="q")
    # Test with Rydberg Sequence
    seq = Sequence(reg, DigitalAnalogDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 2500
    pulse = Pulse.ConstantPulse(duration, np.pi, 0, 0)
    seq.add(pulse, "ch0")
    params = {
        p: _LEGACY_DEFAULTS[p]
        for p in NoiseModel._find_relevant_params(
            [n for n in noise if n not in ["leakage", "eff_noise"]],
            state_prep_error=_LEGACY_DEFAULTS["state_prep_error"],
            amp_sigma=_LEGACY_DEFAULTS["amp_sigma"],
            laser_waist=_LEGACY_DEFAULTS["laser_waist"],
        )
    }
    with_leakage = "leakage" in noise
    if with_leakage or "eff_noise" in noise:
        params["eff_noise_opers"] = [
            (
                qutip.Qobj([[1, 0, 0], [0, 0, 0], [0, 0, 0]]).full()
                if with_leakage
                else matrices["Z"].full()
            )
        ]
        params["eff_noise_rates"] = [0.1 if with_leakage else 0.025]
    n_trajectories = params.pop("runs", None)
    sim = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=NoiseModel(
            with_leakage=with_leakage,
            **params,
        ),
        n_trajectories=n_trajectories,
    )
    assert set(sim.noise_model.noise_types) == set(noise)
    assert [
        op.type == qutip.core.data.CSR
        for op in sim._current_hamiltonian._collapse_ops
    ]
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = sim.run()
    res_samples = res.sample_final_state()
    assert res_samples == Counter(result)
    assert len(sim._current_hamiltonian._collapse_ops) == n_collapse_ops
    trace_2 = np.trace((res.states[-1] ** 2).full())
    assert trace_2 < 1 and not np.isclose(trace_2, 1)
    if "leakage" in noise:
        state = res.get_final_state()
        assert np.all(np.isclose(state[2, :], np.zeros_like(state[2, :])))
        assert np.all(np.isclose(state[:, 2], np.zeros_like(state[:, 2])))


def test_relaxation_noise(capfd):
    seq = Sequence(Register({"q0": (0, 0)}), MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(Pulse.ConstantDetuning(BlackmanWaveform(1000, np.pi), 0, 0), "ryd")
    seq.delay(10000, "ryd")

    sim = QutipEmulator.from_sequence(
        seq, noise_model=NoiseModel(relaxation_rate=0.1)
    )
    assert [
        op.type == qutip.core.data.CSR
        for op in sim._current_hamiltonian._collapse_ops
    ]
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = sim.run(print_progress=True)
    out, _ = capfd.readouterr()
    assert out.rstrip("\n").split("\n") == ["Emulating Trajectory 1/1"]
    start_samples = res.sample_state(1)
    ryd_pop = start_samples["1"]
    assert ryd_pop > start_samples.get("0", 0)
    # The Rydberg state population gradually decays
    for t_ in range(2, 10):
        new_ryd_pop = res.sample_state(t_)["1"]
        assert new_ryd_pop < ryd_pop
        ryd_pop = new_ryd_pop


deph_res = {"111": 978, "110": 12, "011": 7, "101": 3}
depo_res = {
    "111": 827,
    "101": 63,
    "011": 59,
    "110": 40,
    "010": 5,
    "001": 4,
    "000": 1,
    "100": 1,
}
deph_depo_res = {
    "111": 807,
    "101": 64,
    "011": 60,
    "110": 56,
    "001": 5,
    "010": 4,
    "100": 3,
    "000": 1,
}
eff_deph_res = {"111": 961, "101": 15, "110": 14, "011": 9, "001": 1}


@pytest.mark.parametrize(
    "noise, result, n_collapse_ops",
    [
        (("dephasing",), deph_res, 1),
        (("eff_noise",), deph_res, 1),
        (("depolarizing",), depo_res, 3),
        (("dephasing", "depolarizing"), deph_depo_res, 4),
        (("eff_noise", "dephasing"), eff_deph_res, 2),
        (("eff_noise", "leakage"), deph_res, 1),
        (("eff_noise", "leakage", "dephasing"), eff_deph_res, 2),
    ],
)
def test_noises_digital(matrices, noise, result, n_collapse_ops, seq_digital):
    np.random.seed(123)
    # Test with Digital Sequence
    params = {
        p: _LEGACY_DEFAULTS[p]
        for p in NoiseModel._find_relevant_params(
            [n for n in noise if n not in ["leakage", "eff_noise"]],
            state_prep_error=_LEGACY_DEFAULTS["state_prep_error"],
            amp_sigma=_LEGACY_DEFAULTS["amp_sigma"],
            laser_waist=_LEGACY_DEFAULTS["laser_waist"],
        )
    }
    if "dephasing" in noise:
        params["hyperfine_dephasing_rate"] = 0.05
    with_leakage = "leakage" in noise
    if with_leakage or "eff_noise" in noise:
        params["eff_noise_opers"] = [
            (
                qutip.Qobj([[0, 0, 0], [0, 1, 0], [0, 0, 0]]).full()
                if with_leakage
                else matrices["Z"].full()
            )
        ]
        params["eff_noise_rates"] = [0.1 if with_leakage else 0.025]
    sim = QutipEmulator.from_sequence(
        seq_digital,
        sampling_rate=0.01,
        noise_model=NoiseModel(
            with_leakage=with_leakage,
            **params,
        ),
    )
    assert set(sim.noise_model.noise_types) == set(noise)
    assert [
        op.type == qutip.core.data.CSR
        for op in sim._current_hamiltonian._collapse_ops
    ]
    with pytest.raises(
        ValueError,
        match="'relaxation' noise requires addressing of the 'ground-rydberg'",
    ):
        QutipEmulator.from_sequence(
            seq_digital,
            noise_model=NoiseModel(relaxation_rate=0.01),
        )

    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = sim.run()
    res_samples = res.sample_final_state()
    assert res_samples == Counter(result)
    assert len(sim._current_hamiltonian._collapse_ops) == n_collapse_ops * len(
        seq_digital.register.qubits
    )
    trace_2 = np.trace((res.states[-1] ** 2).full())
    assert trace_2 < 1 and not np.isclose(trace_2, 1)
    if "leakage" in noise:
        state = res.get_final_state()
        assert np.all(np.isclose(state[2, :], np.zeros_like(state[2, :])))
        assert np.all(np.isclose(state[:, 2], np.zeros_like(state[:, 2])))


@pytest.mark.parametrize(
    "noise, result, n_collapse_ops",
    [
        (
            ("dephasing",),
            {"111": 961, "101": 15, "110": 14, "011": 9, "001": 1},
            2,
        ),
        (
            ("eff_noise",),
            {"111": 961, "101": 15, "110": 14, "011": 9, "001": 1},
            2,
        ),
        (
            ("relaxation",),
            {"000": 459, "010": 202, "001": 168, "100": 167, "101": 4},
            1,
        ),
        (
            ("dephasing", "relaxation"),
            {"000": 451, "010": 205, "001": 170, "100": 168, "101": 6},
            3,
        ),
        (
            ("eff_noise", "dephasing"),
            {"111": 932, "101": 28, "011": 24, "110": 15, "001": 1},
            4,
        ),
        (
            ("eff_noise", "leakage"),
            {"111": 961, "101": 15, "110": 14, "011": 9, "001": 1},
            2,
        ),
    ],
)
def test_noises_all(matrices, noise, result, n_collapse_ops, seq):
    # Test with Digital+Rydberg Sequence
    params = {}
    if "relaxation" in noise:
        # Bring the states to ggg
        seq.target("control1", "raman")
        seq.add(pi_Y_pulse, "raman")
        seq.target("target", "raman")
        seq.add(pi_Y_pulse, "raman")
        seq.target("control2", "raman")
        seq.add(pi_Y_pulse, "raman")
        # Apply a 2pi pulse on ggg
        seq.declare_channel("ryd_glob", "rydberg_global")
        seq.add(twopi_pulse, "ryd_glob")
        # Measure in the rydberg basis
        seq.measure()
        params["relaxation_rate"] = 1.0
    with_leakage = "leakage" in noise
    if with_leakage:
        deph_op = qutip.Qobj(
            [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
        hyp_deph_op = qutip.Qobj(
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        )
    else:
        deph_op = qutip.Qobj([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
        hyp_deph_op = qutip.Qobj([[0, 0, 0], [0, 0, 0], [0, 0, 1]])

    if "dephasing" in noise:
        params["hyperfine_dephasing_rate"] = 0.1
        params["dephasing_rate"] = 0.1
    if with_leakage or "eff_noise" in noise:
        params["eff_noise_opers"] = [deph_op.full(), hyp_deph_op.full()]
        params["eff_noise_rates"] = [0.2, 0.2]
    sim = QutipEmulator.from_sequence(
        seq,  # resulting state should be hhh
        sampling_rate=0.01,
        noise_model=NoiseModel(
            with_leakage=with_leakage,
            **params,
        ),
    )
    assert set(sim.noise_model.noise_types) == set(noise)
    assert [
        op.type == qutip.core.data.CSR
        for op in sim._current_hamiltonian._collapse_ops
    ]
    with pytest.raises(
        ValueError,
        match="Incompatible shape for effective noise operator n°0.",
    ):
        # Only raised if 'eff_noise' in noise
        QutipEmulator.from_sequence(
            seq,
            noise_model=NoiseModel(
                eff_noise_opers=[matrices["Z"].full()],
                eff_noise_rates=[1.0],
            ),
        )

    with pytest.raises(
        NotImplementedError,
        match="Cannot include depolarizing noise in all-basis.",
    ):
        QutipEmulator.from_sequence(
            seq,
            noise_model=NoiseModel(
                depolarizing_rate=1.0,
            ),
        )

    assert len(sim._current_hamiltonian._collapse_ops) == n_collapse_ops * len(
        seq.register.qubits
    )
    np.random.seed(123)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = sim.run()
    res_samples = res.sample_final_state()
    assert res_samples == Counter(result)
    trace_2 = np.trace((res.states[-1] ** 2).full())
    assert trace_2 < 1 and not np.isclose(trace_2, 1)
    if "leakage" in noise:
        state = res.get_final_state()
        assert np.all(np.isclose(state[3, :], np.zeros_like(state[3, :])))
        assert np.all(np.isclose(state[:, 3], np.zeros_like(state[:, 3])))


@pytest.mark.filterwarnings(
    "ignore:.*'NoiseModel.runs' is deprecated:DeprecationWarning"
)
@pytest.mark.filterwarnings(
    "ignore:Supplying a 'SimConfig' to QutipEmulator:DeprecationWarning"
)
@pytest.mark.filterwarnings(
    "ignore:'SimConfig' has been deprecated:DeprecationWarning"
)
@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_add_config(matrices):
    reg = Register.from_coordinates([(0, 0)], prefix="q")
    seq = Sequence(reg, DigitalAnalogDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 2500
    pulse = Pulse.ConstantPulse(duration, np.pi, 0.0 * 2 * np.pi, 0)
    seq.add(pulse, "ch0")
    with pytest.deprecated_call(
        match="Supplying a 'SimConfig' to QutipEmulator"
    ):
        sim = QutipEmulator.from_sequence(
            seq,
            sampling_rate=0.01,
            config=SimConfig(noise="SPAM", eta=0.5),
        )
    with pytest.raises(ValueError, match="is not a valid"):
        sim.add_config("bad_cfg")
    config = SimConfig(
        noise=(
            "SPAM",
            "doppler",
            "eff_noise",
        ),
        eff_noise_opers=[matrices["I"], matrices["X"]],
        eff_noise_rates=[0.4, 0.6],
        temperature=20000,
    )
    with pytest.deprecated_call(
        match="Supplying a 'SimConfig' to QutipEmulator"
    ):
        sim.add_config(config)
    assert (
        "doppler" in sim.config.noise
        and "SPAM" in sim.config.noise
        and "eff_noise" in sim.config.noise
    )
    assert sim.config.eta == 0.5
    assert sim.config.temperature == 20000.0e-6
    sim.set_config(SimConfig(noise="doppler", laser_waist=175.0))
    sim.add_config(
        SimConfig(
            noise=("SPAM", "amplitude", "dephasing"),
            laser_waist=172.0,
            amp_sigma=1e-2,
        )
    )
    assert (
        "amplitude" in sim.config.noise
        and "dephasing" in sim.config.noise
        and "SPAM" in sim.config.noise
    )
    assert sim.config.laser_waist == 172.0
    assert sim.config.amp_sigma == 1e-2
    sim.set_config(SimConfig(noise="SPAM", eta=0.5))
    sim.add_config(SimConfig(noise="depolarizing"))
    assert "depolarizing" in sim.config.noise
    assert sim._initial_state == qutip.basis(2, 1)
    # Currently in ground state => initial state is extended without warning
    sim.add_config(
        SimConfig(
            noise=("leakage", "eff_noise"),
            eff_noise_opers=[matrices["Z3"]],
            eff_noise_rates=[0.1],
        )
    )
    # With leakage, the state preparation errors (eta=0.5) are part of it
    assert (
        sim._initial_state
        == 0.5 * qutip.basis(3, 1).proj() + 0.5 * qutip.basis(3, 2).proj()
    )
    # Otherwise initial state is set to ground-state
    sim.set_config(SimConfig(noise="SPAM", eta=0.5))
    sim.set_initial_state(qutip.basis(2, 0))
    # A custom initial state is kept when the dimension doesn't change
    sim.set_config(SimConfig(noise="SPAM", eta=0.5))
    assert sim._initial_state == qutip.basis(2, 0)
    with pytest.warns(
        UserWarning,
        match="Current initial state's dimension does not match new dim",
    ):
        with pytest.deprecated_call(
            match="Setting samples_per_run different to 1 is"
        ):
            sim.add_config(
                SimConfig(
                    noise=("leakage", "eff_noise"),
                    eff_noise_opers=[matrices["Z3"]],
                    eff_noise_rates=[0.1],
                )
            )
    assert (
        sim._initial_state
        == 0.5 * qutip.basis(3, 1).proj() + 0.5 * qutip.basis(3, 2).proj()
    )


@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_concurrent_pulses():
    reg = Register({"q0": (0, 0)})
    seq = Sequence(reg, DigitalAnalogDevice)

    seq.declare_channel("ch_local", "rydberg_local", initial_target="q0")
    seq.declare_channel("ch_global", "rydberg_global")

    pulse = Pulse.ConstantPulse(20, 10, 0, 0)

    seq.add(pulse, "ch_local")
    seq.add(pulse, "ch_global", protocol="no-delay")

    # Clean simulation
    sim_no_noise = QutipEmulator.from_sequence(seq)

    # Noisy simulation
    sim_with_noise = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(samples_per_run=5, temperature=50.0),
        n_trajectories=15,
    )

    for t in sim_no_noise.evaluation_times:
        ham_no_noise = sim_no_noise.get_hamiltonian(t)
        ham_with_noise = sim_with_noise.get_hamiltonian(t)
        assert ham_no_noise[0, 1] == ham_with_noise[0, 1]


def test_get_xy_hamiltonian():
    simple_reg = Register.from_coordinates(
        [[0, 10], [10, 0], [0, 0]], prefix="atom"
    )
    detun = 1.0
    amp = 3.0
    rise = Pulse.ConstantPulse(1500, amp, detun, 0.0)
    simple_seq = Sequence(simple_reg, MockDevice)
    simple_seq.declare_channel("ch0", "mw_global")
    simple_seq.set_magnetic_field(0, 1.0, 0.0)
    simple_seq.add(rise, "ch0")

    assert np.isclose(np.linalg.norm(simple_seq.magnetic_field[0:2]), 1)

    simple_sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.03)
    with pytest.raises(
        ValueError, match="less than or equal to the sequence duration"
    ):
        simple_sim.get_hamiltonian(1650)
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        simple_sim.get_hamiltonian(-10)
    # Constant detuning, so |ud><du| term is C_3/r^3 - 2*detuning for any time
    simple_ham = simple_sim.get_hamiltonian(143)
    assert simple_ham[1, 2] == MockDevice.interaction_coeff_xy / 10**3
    assert (
        np.abs(
            simple_ham[1, 4] - (-2 * MockDevice.interaction_coeff_xy / 10**3)
        )
        < 1e-10
    )

    assert simple_ham[0, 1] == 0.5 * amp
    # The detuning on the diagonal depends on how many qubits are in |d>
    np.testing.assert_array_almost_equal(
        np.diag(simple_ham.full()),
        np.array(
            [
                0,  # uuu
                1,  # uud
                1,  # udu
                2,  # udd
                1,  # duu
                2,  # dud
                2,  # ddu
                3,  # ddd
            ]
        )
        * -detun
        + np.array(
            [
                2 + 1 / 8,  # uuu
                1 / 8,  # uud
                1,  # udu
                0,  # udd
                1,  # duu
                0,  # dud
                0,  # ddu
                0,  # ddd
            ]
        )
        * MockDevice.interaction_coeff
        / 1e6,
    )


def test_get_xy_hamiltonian_c3_value():
    """Regression test pinning the C_3 value used in the XY Hamiltonian.

    The expected value here is a number from C3_coeffs.json for
    MockDevice's Rydberg level (70).
    """
    assert MockDevice.rydberg_level == 70

    simple_reg = Register.from_coordinates([[10, 0], [0, 0]], prefix="atom")
    detun = 1.0
    amp = 3.0
    rise = Pulse.ConstantPulse(1500, amp, detun, 0.0)
    simple_seq = Sequence(simple_reg, MockDevice)
    simple_seq.declare_channel("ch0", "mw_global")
    simple_seq.add(rise, "ch0")

    simple_sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.03)
    simple_ham = simple_sim.get_hamiltonian(143)
    # |ud><du| term is C_3/r^3 - 2*detuning for any time, with r = 10 µm
    assert np.isclose(simple_ham[1, 2], C3_LEVEL_70 / 10**3)


def test_run_xy():
    simple_reg = Register.from_coordinates([[10, 0], [0, 0]], prefix="atom")
    detun = 1.0
    amp = 3.0
    rise = Pulse.ConstantPulse(1500, amp, detun, 0.0)
    simple_seq = Sequence(simple_reg, MockDevice)
    simple_seq.declare_channel("ch0", "mw_global")
    simple_seq.add(rise, "ch0")

    sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.01)

    good_initial_array = np.r_[
        1, np.zeros(sim.dim**sim._current_hamiltonian.n_qudits - 1)
    ]
    good_initial_qobj = qutip.tensor(
        [
            qutip.basis(sim.dim, 0)
            for _ in range(sim._current_hamiltonian.n_qudits)
        ]
    )
    sim.set_initial_state(good_initial_array)
    assert sim.initial_state == good_initial_qobj
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run()
        sim.set_initial_state(good_initial_qobj)
        sim.run()

    assert not sim.samples_obj._measurement
    simple_seq.measure(basis="XY")
    sim = QutipEmulator.from_sequence(simple_seq, sampling_rate=0.01)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run()
    assert sim.samples_obj._measurement == "XY"


res_deph_mcarlo = {"0000": 830, "0001": 21, "0010": 3, "0100": 80, "1000": 66}
res_eff_mcarlo = {
    "0000": 923,
    "0001": 22,
    "0010": 5,
    "0100": 25,
    "1000": 25,
}
res_leak_mcarlo = res_eff_mcarlo
res_depol_mcarlo = res_deph_mcarlo
res_deph_atom1_mcarlo = {
    "0000": 804,
    "0001": 105,
    "0010": 12,
    "0100": 54,
    "0101": 8,
    "1000": 17,
}
res_deph_atom2_mcarlo = {
    "0000": 570,
    "0001": 339,
    "0011": 12,
    "0100": 13,
    "1000": 56,
    "1001": 10,
}

res_deph_meq = res_deph_mcarlo
res_eff_meq = {"0000": 851, "0001": 23, "0010": 8, "0100": 57, "1000": 61}
res_leak_meq = {
    "0000": 852,
    "0001": 33,
    "0010": 40,
    "0011": 1,
    "0100": 33,
    "0101": 2,
    "1000": 36,
    "1100": 3,
}
res_depol_meq = {
    "0000": 810,
    "0001": 30,
    "0010": 5,
    "0100": 82,
    "1000": 73,
}
res_deph_atom1_meq = {
    "0000": 804,
    "0001": 105,
    "0010": 12,
    "0100": 54,
    "0101": 8,
    "1000": 17,
}
res_deph_atom2_meq = {
    "0000": 575,
    "0001": 334,
    "0011": 12,
    "0100": 13,
    "1000": 56,
    "1001": 10,
}


@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
@pytest.mark.filterwarnings("ignore:Supplying a 'SimConfig' to QutipEmulator")
@pytest.mark.parametrize(
    "masked_qubit, noise, result, n_collapse_ops, solver",
    [
        (None, "dephasing", res_deph_mcarlo, 1, Solver.MCSOLVER),
        (None, "eff_noise", res_eff_mcarlo, 1, Solver.MCSOLVER),
        (None, "leakage", res_leak_mcarlo, 1, Solver.MCSOLVER),
        (None, "depolarizing", res_depol_mcarlo, 3, Solver.MCSOLVER),
        ("atom0", "dephasing", res_deph_atom1_mcarlo, 1, Solver.MCSOLVER),
        ("atom1", "dephasing", res_deph_atom2_mcarlo, 1, Solver.MCSOLVER),
        (None, "dephasing", res_deph_meq, 1, Solver.MESOLVER),
        (None, "eff_noise", res_eff_meq, 1, Solver.MESOLVER),
        (None, "leakage", res_leak_meq, 1, Solver.MESOLVER),
        (None, "depolarizing", res_depol_meq, 3, Solver.MESOLVER),
        ("atom0", "dephasing", res_deph_atom1_meq, 1, Solver.MESOLVER),
        ("atom1", "dephasing", res_deph_atom2_meq, 1, Solver.MESOLVER),
    ],
)
def test_noisy_xy(
    monkeypatch, matrices, masked_qubit, noise, result, n_collapse_ops, solver
):
    seed = 15092021
    np.random.seed(seed)
    if solver is Solver.MCSOLVER:
        real = sim_module.qutip.mcsolve
        monkeypatch.setattr(
            sim_module.qutip,
            "mcsolve",
            lambda *args, **kwargs: real(*args, **({"seeds": seed} | kwargs)),
        )

    simple_reg = Register.square(2, prefix="atom")
    detun = 1.0
    amp = 3.0
    rise = Pulse.ConstantPulse(1000, amp, detun, 0.0)
    seq = Sequence(simple_reg, MockDevice)
    seq.declare_channel("ch0", "mw_global")
    if masked_qubit is not None:
        seq.config_slm_mask([masked_qubit])
    seq.add(rise, "ch0")

    # SPAM simulation is implemented:
    params = {}
    with_leakage = noise == "leakage"
    if with_leakage or noise == "eff_noise":
        params = dict(
            eff_noise_opers=[
                (matrices["Z3"] if with_leakage else matrices["Z"]).full()
            ],
            eff_noise_rates=[1.0],
        )
    else:
        params[f"{noise}_rate"] = _LEGACY_DEFAULTS[f"{noise}_rate"]

    sim = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.1,
        noise_model=NoiseModel(
            samples_per_run=10,
            with_leakage=with_leakage,
            state_prep_error=0.4,
            p_false_pos=0.01,
            p_false_neg=0.05,
            **params,
        ),
        n_trajectories=15,
        solver=solver,
    )
    assert set(sim.noise_model.noise_types) == (
        {"SPAM", noise}
        if not with_leakage
        else {"SPAM", "leakage", "eff_noise"}
    )
    # With leakage and mesolve, the state preparation errors are part of
    # the initial state instead of being sampled as bad atoms
    prep_in_initial_state = with_leakage and solver is Solver.MESOLVER
    assert sim._current_hamiltonian.noise_trajectory.bad_atoms == (
        dict.fromkeys(simple_reg.qubit_ids, False)
        if prep_in_initial_state
        else {"atom0": True, "atom1": False, "atom2": True, "atom3": False}
    )
    # Collapse operators only act on the good atoms
    n_good_atoms = 4 if prep_in_initial_state else 2
    assert (
        len(sim._current_hamiltonian._collapse_ops)
        == n_good_atoms * n_collapse_ops
    )
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        r = sim.run()
    if prep_in_initial_state:
        # A single run, whose final state is sampled directly
        assert isinstance(r, CoherentResults)
        assert r.sample_final_state() == Counter(result)
    else:
        with pytest.warns(
            UserWarning,
            match=re.escape(
                "'SampledResult.get_samples()' resamples a sampling "
                "distribution"
            ),
        ):
            assert r.sample_final_state() == Counter(result)

    with pytest.raises(
        NotImplementedError, match="mode 'XY' does not support simulation of"
    ):
        QutipEmulator.from_sequence(
            seq,
            noise_model=NoiseModel(temperature=50),
            n_trajectories=1,
        )
    with pytest.raises(ValueError, match="is not a valid"):
        sim.set_config("SimConfig")
    with pytest.raises(
        NotImplementedError, match="simulation of noise types: amplitude"
    ):
        QutipEmulator.from_sequence(
            seq,
            noise_model=NoiseModel(amp_sigma=0.1),
            n_trajectories=1,
        )
    with (
        pytest.deprecated_call(),
        pytest.raises(
            NotImplementedError,
            match="mode 'XY' does not support simulation of",
        ),
    ):
        sim.set_config(
            SimConfig.from_noise_model(NoiseModel(runs=1, temperature=50))
        )
    with (
        pytest.deprecated_call(),
        pytest.raises(
            NotImplementedError,
            match="mode 'XY' does not support simulation of",
        ),
    ):
        sim.add_config(
            SimConfig.from_noise_model(NoiseModel(runs=1, temperature=50))
        )


def test_mask_nopulses():
    """Check interaction between SLM mask and a simulation with no pulses."""
    reg = Register({"q0": (0, 0), "q1": (10, 10), "q2": (-10, -10)})
    for channel_type in ["mw_global", "rydberg_global"]:
        seq_empty = Sequence(reg, MockDevice)
        if channel_type == "mw_global":
            seq_empty.set_magnetic_field(0, 1.0, 0.0)
        seq_empty.declare_channel("ch", channel_type)
        seq_empty.delay(duration=100, channel="ch")
        masked_qubits = ["q2"]
        seq_empty.config_slm_mask(masked_qubits)
        sim_empty = QutipEmulator.from_sequence(seq_empty)

        assert seq_empty._slm_mask_time == []
        assert sampler.sample(seq_empty)._slm_mask.end == 0
        assert sim_empty.samples_obj._slm_mask.end == 0


def test_mask_equals_remove_xy():
    """Check that masking is equivalent to removing the masked qubits in XY.

    A global MW pulse acting on three qubits of which one is masked, should be
    equivalent to acting on a register with only the two unmasked qubits.
    """
    reg_three = Register({"q0": (0, 0), "q1": (10, 10), "q2": (-10, -10)})
    reg_two = Register({"q0": (0, 0), "q1": (10, 10)})
    pulse = Pulse.ConstantPulse(100, 10, 0, 0)

    # Masked simulation
    seq_masked = Sequence(reg_three, MockDevice)
    seq_masked.set_magnetic_field(0, 1.0, 0.0)
    seq_masked.declare_channel("ch_masked", "mw_global")
    masked_qubits = ["q2"]
    seq_masked.config_slm_mask(masked_qubits)
    seq_masked.add(pulse, "ch_masked")
    sim_masked = QutipEmulator.from_sequence(seq_masked)
    # Simulation cannot be run on a device not having an SLM mask
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Samples use an SLM mask but device 'AnalogDevice' does not "
            "support one."
        ),
    ):
        QutipEmulator(sampler.sample(seq_masked), reg_three, AnalogDevice)
    # Simulation cannot be run on a register not defining "q2"
    with pytest.raises(
        ValueError,
        match=re.escape(
            "The ids of qubits targeted in the SLM mask must be defined in "
            "the register; SLM mask targets {'q2'}. Among them, {'q2'} not in "
            "['q0', 'q1']."
        ),
    ):
        QutipEmulator(sampler.sample(seq_masked), reg_two, MockDevice)
    # Simulation on reduced register
    seq_two = Sequence(reg_two, MockDevice)
    seq_two.set_magnetic_field(0, 1.0, 0.0)
    seq_two.declare_channel("ch_two", "mw_global")
    seq_two.add(pulse, "ch_two")
    sim_two = QutipEmulator.from_sequence(seq_two)

    # Check equality before mask release. At the terminal time (t = tf),
    # the mask is released and the masked qubit participates in interaction.
    # Note: sampling_times are in µs, but get_hamiltonian expects time in ns.
    tf = seq_masked._slm_mask_time[1]
    for t_us in sim_two.sampling_times:
        t_ns = t_us * 1000
        if t_ns < tf:
            ham_masked = sim_masked.get_hamiltonian(t_ns)
            ham_two = sim_two.get_hamiltonian(t_ns)
            assert ham_masked == qutip.tensor(ham_two, qutip.qeye(2))


@pytest.mark.parametrize("sampling_rate", [0.1, 0.5, 1.0])
def test_mask_two_pulses_xy(sampling_rate):
    """Similar to test_mask_equals_remove, but with more pulses afterwards.

    Three XY global pulses act on a three qubit register, with one qubit masked
    during the first pulse.
    """
    reg_three = Register({"q0": (0, 0), "q1": (10, 10), "q2": (-10, -10)})
    reg_two = Register({"q0": (0, 0), "q1": (10, 10)})
    pulse = Pulse.ConstantPulse(100, 10, 0, 0)
    no_pulse = Pulse.ConstantPulse(100, 0, 0, 0)

    # Masked simulation
    seq_masked = Sequence(reg_three, MockDevice)
    seq_masked.declare_channel("ch_masked", "mw_global")
    masked_qubits = ["q2"]
    seq_masked.config_slm_mask(masked_qubits)
    seq_masked.add(pulse, "ch_masked")  # First pulse: masked
    seq_masked.add(pulse, "ch_masked")  # Second pulse: unmasked
    seq_masked.add(pulse, "ch_masked")  # Third pulse: unmasked
    sim_masked = QutipEmulator.from_sequence(
        seq_masked, sampling_rate=sampling_rate
    )

    # Unmasked simulation on full register
    seq_three = Sequence(reg_three, MockDevice)
    seq_three.declare_channel("ch_three", "mw_global")
    seq_three.add(no_pulse, "ch_three")
    seq_three.add(pulse, "ch_three")
    seq_three.add(pulse, "ch_three")
    sim_three = QutipEmulator.from_sequence(
        seq_three, sampling_rate=sampling_rate
    )

    # Unmasked simulation on reduced register
    seq_two = Sequence(reg_two, MockDevice)
    seq_two.declare_channel("ch_two", "mw_global")
    seq_two.add(pulse, "ch_two")
    seq_two.add(no_pulse, "ch_two")
    seq_two.add(no_pulse, "ch_two")
    sim_two = QutipEmulator.from_sequence(seq_two, sampling_rate=sampling_rate)

    ti = seq_masked._slm_mask_time[0]
    tf = seq_masked._slm_mask_time[1]
    # Note: sampling_times are in µs, but get_hamiltonian expects time in ns.
    # Mask is active during ti <= t < tf; at t = tf it is released.
    for t_us in sim_masked.sampling_times:
        t_ns = t_us * 1000
        ham_masked = sim_masked.get_hamiltonian(t_ns)
        ham_three = sim_three.get_hamiltonian(t_ns)
        ham_two = sim_two.get_hamiltonian(t_ns)
        if ti <= t_ns < tf:
            assert ham_masked == qutip.tensor(ham_two, qutip.qeye(2))
        else:
            assert ham_masked == ham_three

    # Exchange terms are unaffected by the drive. Probe between sampling
    # points as well as at the boundary to exclude interpolation leakage.
    for t_ns in (tf - 0.25, tf, tf + 0.25):
        masked = sim_masked.get_hamiltonian(t_ns).full()
        unmasked = sim_three.get_hamiltonian(t_ns).full()
        assert masked[2, 4] == pytest.approx(unmasked[2, 4])
        expected = 0 if t_ns < tf else unmasked[1, 2]
        assert masked[1, 2] == pytest.approx(expected)


def test_mask_local_channel():
    seq_ = Sequence(
        Register.square(2, prefix="q"),
        MockDevice,
    )
    seq_.declare_channel("rydberg_global", "rydberg_global")
    pulse = Pulse.ConstantPulse(1000, 10, 0, 0)
    seq_.config_slm_mask(["q0", "q3"])
    seq_.add(pulse, "rydberg_global")

    seq_.declare_channel("raman_local", "raman_local", initial_target="q0")
    pulse2 = Pulse.ConstantPulse(1000, 10, -5, np.pi)
    seq_.add(pulse2, "raman_local", protocol="no-delay")

    assert seq_._slm_mask_time == [0, 1000]
    assert seq_._slm_mask_targets == {"q0", "q3"}
    sim = QutipEmulator.from_sequence(seq_)
    assert np.array_equal(
        sim._current_hamiltonian.samples.to_nested_dict()["Global"][
            "ground-rydberg"
        ]["amp"],
        np.concatenate((pulse.amplitude.samples, [0])),
    )
    assert np.array_equal(
        sim._current_hamiltonian.samples.to_nested_dict()["Global"][
            "ground-rydberg"
        ]["det"],
        np.concatenate((pulse.detuning.samples, [0])),
    )
    assert np.all(
        sim._current_hamiltonian.samples.to_nested_dict()["Global"][
            "ground-rydberg"
        ]["phase"]
        == 0.0
    )
    qubits = ["q0", "q1", "q2", "q3"]
    masked_qubits = ["q0", "q3"]
    for q in qubits:
        if q in masked_qubits:
            assert np.array_equal(
                sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                    "ground-rydberg"
                ][q]["det"],
                np.concatenate((-10 * pulse.amplitude.samples, [0])),
            )
        else:
            assert np.all(
                sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                    "ground-rydberg"
                ][q]["det"]
                == 0.0
            )
        assert np.all(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                "ground-rydberg"
            ][q]["amp"]
            == 0.0
        )
        assert np.all(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                "ground-rydberg"
            ][q]["phase"]
            == 0.0
        )

    assert np.array_equal(
        sim._current_hamiltonian.samples.to_nested_dict()["Local"]["digital"][
            "q0"
        ]["amp"],
        np.concatenate((pulse2.amplitude.samples, [0])),
    )
    assert np.array_equal(
        sim._current_hamiltonian.samples.to_nested_dict()["Local"]["digital"][
            "q0"
        ]["det"],
        np.concatenate((pulse2.detuning.samples, [0])),
    )
    assert np.all(
        np.isclose(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                "digital"
            ]["q0"]["phase"],
            np.concatenate((np.pi * np.ones(1000), [0])),
        )
    )


def test_effective_size_intersection():
    simple_reg = Register.square(2, prefix="atom")
    rise = Pulse.ConstantPulse(1500, 0, 0, 0)
    for channel_type in ["mw_global", "rydberg_global"]:
        np.random.seed(15092021)
        seq = Sequence(simple_reg, MockDevice)
        seq.declare_channel("ch0", channel_type)
        seq.add(rise, "ch0")
        seq.config_slm_mask(["atom0"])

        sim = QutipEmulator.from_sequence(
            seq,
            sampling_rate=0.01,
            noise_model=NoiseModel(
                samples_per_run=1,
                state_prep_error=0.4,
                p_false_pos=0.01,
                p_false_neg=0.05,
            ),
            n_trajectories=15,
        )
        assert sim._current_hamiltonian.noise_trajectory.bad_atoms == {
            "atom0": True,
            "atom1": False,
            "atom2": True,
            "atom3": False,
        }
        assert sim.get_hamiltonian(0) != 0 * sim.build_operator(
            [("I", "global")]
        )


@pytest.mark.parametrize(
    "channel_type",
    [
        "mw_global",
        "rydberg_global",
        "raman_global",
    ],
)
@pytest.mark.filterwarnings("ignore:Setting samples_per_run different to 1 is")
def test_effective_size_disjoint(channel_type):
    simple_reg = Register.square(2, prefix="atom")
    amp = 1
    rise = Pulse.ConstantPulse(1500, amp, 0, 0)
    np.random.seed(15092021)
    seq = Sequence(simple_reg, MockDevice)
    seq.declare_channel("ch0", channel_type)
    seq.add(rise, "ch0")
    seq.config_slm_mask(["atom1"])
    assert seq._slm_mask_time == [0, 1500]
    sim = QutipEmulator.from_sequence(
        seq,
        sampling_rate=0.01,
        noise_model=NoiseModel(
            samples_per_run=5,
            state_prep_error=0.4,
            p_false_pos=0.01,
            p_false_neg=0.05,
        ),
        n_trajectories=15,
    )
    assert sim._current_hamiltonian.noise_trajectory.bad_atoms == {
        "atom0": True,
        "atom1": False,
        "atom2": True,
        "atom3": False,
    }
    if channel_type == "mw_global":
        assert sim.get_hamiltonian(0) == 0.5 * amp * sim.build_operator(
            [(qutip.sigmax(), ["atom3"])]
        )
    else:
        basis = (
            "ground-rydberg" if channel_type == "rydberg_global" else "digital"
        )
        assert np.array_equal(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][basis][
                "atom1"
            ]["amp"],
            np.concatenate((rise.amplitude.samples, [0])),
        )
        assert np.array_equal(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][basis][
                "atom3"
            ]["amp"],
            np.concatenate((rise.amplitude.samples, [0])),
        )
        # SLM
        assert np.all(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                "ground-rydberg"
            ]["atom1"]["det"]
            == -10 * np.concatenate((rise.amplitude.samples, [0]))
        )
        if channel_type == "raman_global":
            assert np.all(
                sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                    basis
                ]["atom1"]["det"]
                == 0.0
            )
        assert np.all(
            sim._current_hamiltonian.samples.to_nested_dict()["Local"][basis][
                "atom3"
            ]["det"]
            == 0.0
        )
        for q in ["atom1", "atom3"]:
            assert np.all(
                sim._current_hamiltonian.samples.to_nested_dict()["Local"][
                    basis
                ][q]["phase"]
                == 0.0
            )


@pytest.mark.parametrize(
    "propagation_dir", (None, (1, 0, 0), (0, 1, 0), (0, 0, 1))
)
def test_simulation_with_modulation(
    mod_device, reg, propagation_dir, patch_plt_show
):
    channels = mod_device.channels
    channels["rydberg_global"] = dataclasses.replace(
        channels["rydberg_global"], propagation_dir=propagation_dir
    )
    mod_device = dataclasses.replace(
        mod_device, channel_objects=tuple(channels.values()), channel_ids=None
    )
    seq = Sequence(reg, mod_device)
    seq.declare_channel("ch0", "rydberg_global")
    seq.config_slm_mask({"control1"})
    pulse1 = Pulse.ConstantPulse(120, 1, 0, 2.0)
    seq.add(pulse1, "ch0")

    with pytest.raises(
        NotImplementedError,
        match="Simulation of sequences combining an SLM mask and output "
        "modulation is not supported.",
    ):
        QutipEmulator.from_sequence(seq, with_modulation=True)

    seq = Sequence(reg, mod_device)
    seq.declare_channel("ch0", "rydberg_global")
    seq.declare_channel("ch1", "raman_local", initial_target="target")
    seq.add(pulse1, "ch1")
    seq.target("control1", "ch1")
    seq.add(pulse1, "ch1")
    seq.add(pulse1, "ch0")
    ch1_obj = seq.declared_channels["ch1"]
    pulse1_mod_samples = ch1_obj.modulate(pulse1.amplitude.samples).as_array()
    mod_dt = pulse1.duration + pulse1.fall_time(ch1_obj)
    assert pulse1_mod_samples.size == mod_dt

    noise_model = NoiseModel(
        samples_per_run=1, temperature=50, laser_waist=175.0
    )
    sim = QutipEmulator.from_sequence(
        seq,
        with_modulation=True,
        noise_model=noise_model,
        n_trajectories=15,
    )

    assert (
        sim._current_hamiltonian.samples.to_nested_dict()["Global"] == {}
    )  # All samples stored in local
    raman_samples = sim._current_hamiltonian.samples.to_nested_dict()["Local"][
        "digital"
    ]
    # Local pulses
    for qid, time_slice in [
        ("target", slice(0, mod_dt)),
        ("control1", slice(mod_dt, 2 * mod_dt)),
    ]:
        np.testing.assert_allclose(
            raman_samples[qid]["amp"][time_slice],
            pulse1_mod_samples,
            atol=1e-2,
        )
        np.testing.assert_equal(
            raman_samples[qid]["det"][time_slice],
            sim._current_hamiltonian.noise_trajectory.doppler_detune[qid],
        )
        np.testing.assert_allclose(
            raman_samples[qid]["phase"][time_slice], float(pulse1.phase)
        )

    def pos_factor(qid):
        if propagation_dir is None or propagation_dir == (0, 1, 0):
            # Optical axis long y, x dicates the distance
            r = reg.qubits[qid].as_array()[0]
        elif propagation_dir == (1, 0, 0):
            # Optical axis long x, y dicates the distance
            r = reg.qubits[qid].as_array()[1]
        else:
            # Optical axis long z, use distance to origin
            assert propagation_dir == (0, 0, 1)
            r = np.linalg.norm(reg.qubits[qid].as_array())

        w0 = noise_model.laser_waist
        return np.exp(-((r / w0) ** 2))

    # Global pulse
    time_slice = slice(2 * mod_dt, 3 * mod_dt)
    rydberg_samples = sim._current_hamiltonian.samples.to_nested_dict()[
        "Local"
    ]["ground-rydberg"]
    noise_amp_base = rydberg_samples["target"]["amp"][time_slice] / (
        pulse1_mod_samples * pos_factor("target")
    )
    for qid in reg.qubit_ids:
        np.testing.assert_allclose(
            rydberg_samples[qid]["amp"][time_slice],
            pulse1_mod_samples * noise_amp_base * pos_factor(qid),
        )
        np.testing.assert_equal(
            rydberg_samples[qid]["det"][time_slice],
            sim._current_hamiltonian.noise_trajectory.doppler_detune[qid],
        )
        np.testing.assert_allclose(
            rydberg_samples[qid]["phase"][time_slice], float(pulse1.phase)
        )
    # Drawing with modulation
    sim.draw()


def test_initial_state_sim():
    seq = Sequence(
        Register({"q0": (-6, 0), "q1": (0, 0), "q2": (6, 0)}), AnalogDevice
    )
    seq.declare_channel("ising", "rydberg_global")
    seq.add(Pulse.ConstantPulse(4000, 9.28, 18.7, 0), "ising")
    L = len(seq.register.qubits)
    initial_state = np.ones(2**L)
    emulator = QutipEmulator.from_sequence(seq)
    emulator.set_initial_state(initial_state)
    np.random.seed(123)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = emulator.run()
    final_state = res.get_final_state()
    assert np.all(
        np.isclose(
            final_state.full(),
            np.array(
                [
                    [0.28985369 + 0.13530479j],
                    [0.40220557 + 0.0j],
                    [0.27445983 + 0.15541026j],
                    [0.29608403 + 0.06155379j],
                    [0.40220557 + 0.0j],
                    [0.36173532 - 0.01617572j],
                    [0.29608403 + 0.06155379j],
                    [0.36931122 - 0.15570528j],
                ]
            ),
            1e-2,
        )
    )


def test_amp_sigma_noise():
    reg = Register({"q0": (0, 0), "q1": (10, 10)})
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    seq.declare_channel("ch1", "raman_local", initial_target="q0")
    seq.declare_channel("ch2", "raman_local", initial_target="q1")

    pulse1 = Pulse.ConstantPulse(120, 1, 0, 2.0)
    # Added twice to check the fluctuation doesn't change from pulse to pulse
    seq.add(pulse1, "ch0")
    seq.add(pulse1, "ch0")
    # The two local channels target alternating qubits on the same basis
    seq.add(pulse1, "ch1", protocol="no-delay")
    seq.target("q1", "ch1")
    seq.add(pulse1, "ch1", protocol="no-delay")
    # ch2 targets only q1
    seq.add(pulse1, "ch2", protocol="no-delay")

    sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(amp_sigma=0.1),
        n_trajectories=1,
    )

    noiseless_samples = QutipEmulator.from_sequence(
        seq
    ).samples_obj.to_nested_dict(all_local=True)
    # All samples are local (because of the noise)
    sim_samples = sim._current_hamiltonian.samples.to_nested_dict()
    amp_factors = {}
    assert sim_samples["Global"] == {}

    # Global channel, ground-rydberg basis
    ryd_samples_dict = sim_samples["Local"]["ground-rydberg"]
    amp_factors["ch0"] = ryd_samples_dict["q0"]["amp"][0] / pulse1.amplitude[0]
    for qid in reg.qubit_ids:
        np.testing.assert_equal(
            noiseless_samples["Local"]["ground-rydberg"][qid]["amp"]
            * amp_factors["ch0"],
            ryd_samples_dict[qid]["amp"],
        )

    # Local channels, digital basis
    dig_samples_dict = sim_samples["Local"]["digital"]
    # Ch1 starts with q0
    amp_factors["ch1"] = dig_samples_dict["q0"]["amp"][0] / pulse1.amplitude[0]
    # Ch2 starts with q1
    amp_factors["ch2"] = dig_samples_dict["q1"]["amp"][0] / pulse1.amplitude[0]

    # All factors are different than 1. and greater than 0.
    assert all(
        amp_factors[ch] > 0 and amp_factors[ch] != 1 for ch in amp_factors
    )
    # The amplitude factors are different between channels
    assert len(set(amp_factors.values())) == len(amp_factors)

    # q0 is acted only be ch1, so we use just the ch1 amp_factor
    np.testing.assert_equal(
        noiseless_samples["Local"]["digital"]["q0"]["amp"]
        * amp_factors["ch1"],
        dig_samples_dict["q0"]["amp"],
    )

    # q1 is acted by both channels
    expected_q1_dig_samples = noiseless_samples["Local"]["digital"]["q1"][
        "amp"
    ]
    # First pulse on q1 is applied by ch2
    expected_q1_dig_samples[: pulse1.duration] *= amp_factors["ch2"]
    # Second pulse on q1 is applied by ch1
    expected_q1_dig_samples[-pulse1.duration - 1 :] *= amp_factors["ch1"]
    np.testing.assert_equal(
        expected_q1_dig_samples, dig_samples_dict["q1"]["amp"]
    )


def test_detuning_noise():
    duration = 10
    np.random.seed(1337)
    reg = Register({"q0": (0, 0), "q1": (10, 10)})
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    seq.declare_channel("ch1", "raman_local", initial_target="q0")
    seq.declare_channel("ch2", "raman_local", initial_target="q1")

    pulse1 = Pulse.ConstantPulse(duration, 0, 0, 0)
    # Added twice to check the fluctuation doesn't change from pulse to pulse
    seq.add(pulse1, "ch0")
    seq.add(pulse1, "ch0")
    # The two local channels target alternating qubits on the same basis
    seq.add(pulse1, "ch1", protocol="no-delay")
    seq.add(pulse1, "ch2", protocol="no-delay")

    sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(detuning_sigma=0.1),
        n_trajectories=1,
    )
    sim_samples = sim._current_hamiltonian.samples.to_nested_dict()

    rydberg_0 = sim_samples["Local"]["ground-rydberg"]["q0"]["det"]
    rydberg_1 = sim_samples["Local"]["ground-rydberg"]["q1"]["det"]
    digital_0 = sim_samples["Local"]["digital"]["q0"]["det"]
    digital_1 = sim_samples["Local"]["digital"]["q1"]["det"]
    assert np.allclose(
        rydberg_0, np.array([-0.04902824] * (2 * duration) + [0.0])
    )
    assert np.allclose(
        rydberg_1, np.array([-0.04902824] * (2 * duration) + [0.0])
    )
    assert np.allclose(
        digital_0,
        np.array([-0.17550787] * (duration) + [0.0] * (duration + 1)),
    )
    assert np.allclose(
        digital_1,
        np.array([-0.20112646] * (duration) + [0.0] * (duration + 1)),
    )


def test_detuning_hf_noise(monkeypatch):
    # Pulse creation
    np.random.seed(1337)
    duration = 10
    reg = Register({"q0": (0, 0), "q1": (10, 10)})
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    seq.declare_channel("ch1", "raman_local", initial_target="q0")
    seq.declare_channel("ch2", "raman_local", initial_target="q1")

    pulse1 = Pulse.ConstantPulse(duration, 0, 0, 0)
    # Added twice to check the fluctuation doesn't change from pulse to pulse
    seq.add(pulse1, "ch0")
    seq.add(pulse1, "ch0")
    # The two local channels target alternating qubits on the same basis
    seq.add(pulse1, "ch1", protocol="no-delay")
    seq.add(pulse1, "ch2", protocol="no-delay")

    noise_mod = NoiseModel(
        detuning_hf_psd=2.0 * np.pi * np.array([1, 2, 3]),
        detuning_hf_omegas=2.0 * np.pi * np.array([4, 5, 6]),
    )
    sim = QutipEmulator.from_sequence(
        seq, noise_model=noise_mod, n_trajectories=1
    )
    sim_samples = sim._current_hamiltonian.samples.to_nested_dict()

    rydberg_0 = sim_samples["Local"]["ground-rydberg"]["q0"]["det"]
    rydberg_1 = sim_samples["Local"]["ground-rydberg"]["q1"]["det"]
    digital_0 = sim_samples["Local"]["digital"]["q0"]["det"]
    digital_1 = sim_samples["Local"]["digital"]["q1"]["det"]

    rydberg_expected = [
        -17.09974803,
        -17.62331808,
        -18.12297186,
        -18.59816646,
        -19.04839245,
        -19.47317443,
        -19.87207157,
        -20.24467805,
        -20.59062348,
        -20.9095733,
        -21.20122904,
        -21.46532868,
        -21.70164676,
        -21.90999467,
        -22.09022068,
        -22.24221006,
        -22.36588509,
        -22.46120504,
        -22.52816608,
        -22.56680119,
        0.0,
    ]
    assert np.allclose(rydberg_0, rydberg_expected)
    assert np.allclose(rydberg_1, rydberg_expected)

    digital_0_expected = [
        -20.70981369,
        -20.9854774,
        -21.23382708,
        -21.4546608,
        -21.64781307,
        -21.81315499,
        -21.95059426,
        -22.06007519,
        -22.1415786,
        -22.19512177,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    assert np.allclose(digital_0, digital_0_expected)

    digital_1_expected = [
        -20.13322478,
        -19.96053451,
        -19.76371088,
        -19.54313969,
        -19.29923617,
        -19.03244438,
        -18.74323637,
        -18.43211151,
        -18.09959565,
        -17.74624031,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    assert np.allclose(digital_1, digital_1_expected)


@pytest.mark.parametrize(
    ("noise"),
    (
        {"detuning_sigma": 1.0},
        {"amp_sigma": 1.0},
        {
            "temperature": 10,
        },
        {
            "temperature": 10,
            "disable_doppler": True,
            "trap_depth": 1000,
            "trap_waist": 0.1,
        },
        {"detuning_hf_psd": [1.0, 2.0], "detuning_hf_omegas": [3.0, 4.0]},
    ),
)
def test_noisy_runs(noise):
    np.random.seed(1337)
    duration = 10
    reg = Register({"q0": (0, 0), "q1": (10, 10)})
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    seq.declare_channel("ch1", "raman_local", initial_target="q0")
    seq.declare_channel("ch2", "raman_local", initial_target="q1")

    pulse1 = Pulse.ConstantPulse(duration, 0, 0, 0)
    # Added twice to check the fluctuation doesn't change from pulse to pulse
    seq.add(pulse1, "ch0")
    seq.add(pulse1, "ch0")
    # The two local channels target alternating qubits on the same basis
    seq.add(pulse1, "ch1", protocol="no-delay")
    seq.add(pulse1, "ch2", protocol="no-delay")
    nruns = 2
    noise_mod = NoiseModel(**noise)
    sim = QutipEmulator.from_sequence(
        seq, noise_model=noise_mod, n_trajectories=nruns
    )
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        with patch.object(
            QutipEmulator, "_run_solver", wraps=sim._run_solver
        ) as mock_run_solver:
            result = sim.run()
            assert mock_run_solver.call_count == nruns
            assert isinstance(result, NoisyResults)


@pytest.mark.parametrize(
    "noise_data, expected",
    [
        (dict(noise_types="doppler"), True),
        (dict(noise_types="amplitude", amp_sigma=1.0), True),
        (dict(noise_types="amplitude", amp_sigma=0.0), False),
        (dict(noise_types="detuning"), True),
        (dict(noise_types="register"), True),
        (dict(noise_types="SPAM", state_prep_error=0.0), False),
        (
            dict(noise_types="SPAM", state_prep_error=1.0, with_leakage=False),
            True,
        ),
        (
            dict(noise_types="SPAM", state_prep_error=1.0, with_leakage=True),
            False,
        ),
        (dict(noise_types="other"), False),
        (dict(noise_types={"other", "detuning"}), True),
    ],
    ids=[
        "doppler",
        "amplitude!=0",
        "amplitude=0",
        "detuning",
        "register",
        "SPAM, state_prep_error=0",
        "SPAM, state_prep_error!=0",
        "SPAM, state_prep_error!=0, with leakage",
        "not shot_to_shot and not SPAM noise",
        "detuning + other noise",
    ],
)
def test_has_stochastic_noise(noise_data, expected):
    fake_noise_model = SimpleNamespace(**noise_data)
    assert _has_stochastic_noise(fake_noise_model) is expected


@pytest.mark.parametrize(
    "solver, noise_types, in_initial_state",
    [
        (Solver.DEFAULT, "SPAM", True),
        (Solver.MESOLVER, "SPAM", True),
        (Solver.MCSOLVER, "SPAM", False),
        # With other stochastic noise, the default solver is mcsolve
        (Solver.DEFAULT, {"SPAM", "doppler"}, False),
        (Solver.MESOLVER, {"SPAM", "doppler"}, True),
    ],
)
def test_state_prep_in_initial_state(solver, noise_types, in_initial_state):
    # With leakage and mesolve, the state preparation errors are part of
    # the initial state; with mcsolve, bad atoms are still sampled
    fake_noise_model = SimpleNamespace(
        noise_types=noise_types, state_prep_error=0.1, with_leakage=True
    )
    assert (
        _state_prep_in_initial_state(fake_noise_model, solver)
        is in_initial_state
    )
    assert _has_stochastic_noise(fake_noise_model, solver) is (
        not in_initial_state or "doppler" in noise_types
    )


def test_state_prep_errors_in_initial_state(monkeypatch):
    leak = np.zeros((3, 3))
    leak[2, 0] = 1.0  # |x><r|
    noise_model = NoiseModel(
        state_prep_error=0.1,
        with_leakage=True,
        eff_noise_rates=(0.05,),
        eff_noise_opers=(leak,),
    )
    reg = Register.from_coordinates([(0, 0), (8, 0), (0, 8)], prefix="q")
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(Pulse.ConstantDetuning(BlackmanWaveform(500, np.pi), 0, 0), "ryd")

    # Each atom starts in 'x' with probability 'state_prep_error', so no
    # bad atoms are sampled and 'n_trajectories' isn't needed
    sim = QutipEmulator.from_sequence(seq, noise_model=noise_model)
    one_atom = 0.9 * qutip.basis(3, 1).proj() + 0.1 * qutip.basis(3, 2).proj()
    assert sim.initial_state == qutip.tensor([one_atom] * 3)
    trajectories = sim._hamiltonian_data.noise_trajectories
    assert len(trajectories) == 1
    assert not any(trajectories[0].trajectory.bad_atoms.values())
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        res = sim.run()
    assert isinstance(res, CoherentResults)
    mixed_dist = res[-1].sampling_dist

    # It matches sampling bad atoms, which is still done with mcsolve
    seed = 1234
    np.random.seed(seed)
    real = sim_module.qutip.mcsolve
    monkeypatch.setattr(
        sim_module.qutip,
        "mcsolve",
        lambda *args, **kwargs: real(*args, **({"seeds": seed} | kwargs)),
    )
    sampled_sim = QutipEmulator.from_sequence(
        seq,
        noise_model=noise_model,
        solver=Solver.MCSOLVER,
        n_trajectories=2000,
    )
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        sampled_dist = sampled_sim.run()[-1].sampling_dist
    for bitstring in mixed_dist.keys() | sampled_dist.keys():
        assert np.isclose(
            mixed_dist.get(bitstring, 0),
            sampled_dist.get(bitstring, 0),
            atol=0.02,
        )

    # With mcsolve, 'n_trajectories' is still needed
    with pytest.raises(ValueError, match="'n_trajectories' must be defined"):
        QutipEmulator.from_sequence(
            seq, noise_model=noise_model, solver=Solver.MCSOLVER
        )

    # The errors also apply when the ground state is given explicitly
    sim.set_initial_state(qutip.tensor([qutip.basis(3, 1)] * 3))
    assert sim.initial_state == qutip.tensor([one_atom] * 3)

    # Another initial state still can't be combined with the errors
    sim.set_initial_state(qutip.tensor([qutip.basis(3, 0)] * 3))
    with pytest.raises(
        NotImplementedError,
        match="Can't combine state preparation errors with an initial state",
    ):
        with pytest.warns(
            DeprecationWarning, match="QutipEmulator is deprecated"
        ):
            sim.run()

    # With other stochastic noise, the default solver is mcsolve, so bad
    # atoms are still sampled
    np.random.seed(seed)
    doppler_sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(
            state_prep_error=0.5,
            with_leakage=True,
            eff_noise_rates=(0.05,),
            eff_noise_opers=(leak,),
            temperature=50.0,
        ),
        n_trajectories=10,
    )
    assert doppler_sim.initial_state.isket
    assert any(
        any(traj.trajectory.bad_atoms.values())
        for traj in doppler_sim._hamiltonian_data.noise_trajectories
    )
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        assert isinstance(doppler_sim.run(), NoisyResults)

    # With mesolve, each trajectory starts with the errors in the initial
    # state instead
    doppler_sim = QutipEmulator.from_sequence(
        seq,
        noise_model=NoiseModel(
            state_prep_error=0.5,
            with_leakage=True,
            eff_noise_rates=(0.05,),
            eff_noise_opers=(leak,),
            temperature=50.0,
        ),
        solver=Solver.MESOLVER,
        n_trajectories=10,
    )
    assert doppler_sim.initial_state.isoper
    trajectories = doppler_sim._hamiltonian_data.noise_trajectories
    assert len(trajectories) == 10
    assert not any(
        any(traj.trajectory.bad_atoms.values()) for traj in trajectories
    )
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        assert isinstance(doppler_sim.run(), NoisyResults)


@pytest.mark.parametrize("dtype", ["Dense", "CSR"])
@pytest.mark.parametrize("all_ground", [True, False])
def test_initial_state_keeps_dtype(dtype, all_ground):
    reg = Register.from_coordinates([(0, 0), (8, 0)], prefix="q")
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(Pulse.ConstantPulse(100, 1, 0, 0), "ryd")
    sim = QutipEmulator.from_sequence(seq)
    state = qutip.basis([2, 2], [1, 1 if all_ground else 0], dtype=dtype)
    sim.set_initial_state(state)
    assert sim.initial_state == state
    assert sim.initial_state.dtype is state.dtype


def test_density_matrix_initial_state():
    reg = Register.from_coordinates([(0, 0), (8, 0)], prefix="q")
    seq = Sequence(reg, MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(Pulse.ConstantDetuning(BlackmanWaveform(500, np.pi), 0, 0), "ryd")
    sim = QutipEmulator.from_sequence(seq)
    ket = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    sim.set_initial_state(ket)
    with pytest.warns(DeprecationWarning, match="QutipEmulator is deprecated"):
        ket_dist = sim.run()[-1].sampling_dist

    # Without noise, a density matrix is evolved with mesolve instead of
    # sesolve, and gives the same result as the state vector
    for density_matrix in (ket.proj(), ket.proj().full()):
        sim.set_initial_state(density_matrix)
        assert sim.initial_state == ket.proj()
        with pytest.warns(
            DeprecationWarning, match="QutipEmulator is deprecated"
        ):
            res = sim.run()
        assert res.states[-1].isoper
        dm_dist = res[-1].sampling_dist
        for bitstring in ket_dist.keys() | dm_dist.keys():
            assert np.isclose(
                ket_dist.get(bitstring, 0), dm_dist.get(bitstring, 0)
            )


def test_qutip_default_solver_call(seq):
    eff_noise_params = dict(dephasing_rate=0.1)
    stochastic_noise_params = dict(detuning_sigma=0.1)

    with (
        patch.object(sim_module.qutip, "mesolve") as me,
        patch.object(sim_module.qutip, "sesolve") as se,
        patch.object(sim_module.qutip, "mcsolve") as mc,
    ):

        solvers_and_params = {
            "mesolve": eff_noise_params,
            "sesolve": stochastic_noise_params,
            "mcsolve": eff_noise_params | stochastic_noise_params,
        }
        solver_mocks = {"mesolve": me, "sesolve": se, "mcsolve": mc}

        for solver_name, noise_param in solvers_and_params.items():
            for solver in solver_mocks.values():
                solver.reset_mock()
                solver.side_effect = RuntimeError("stop after solver")

            with pytest.raises(RuntimeError, match="stop after solver"):
                qutip_config = QutipConfig(
                    observables=[StateResult(evaluation_times=[1.0])],
                    noise_model=NoiseModel(**noise_param),
                    n_trajectories=1,
                )
                qutip_sim = QutipBackendV2(seq, config=qutip_config)
                qutip_sim.run()

            for name, mock in solver_mocks.items():
                if name == solver_name:
                    mock.assert_called_once()
                else:
                    mock.assert_not_called()


@pytest.mark.parametrize("as_str", [False, True])
def test_qutip_parametric_solver_call(seq, as_str):
    eff_noise_params = dict(dephasing_rate=0.1)
    stochastic_noise_params = dict(detuning_sigma=0.1)
    all_noises = eff_noise_params | stochastic_noise_params

    with (
        patch.object(sim_module.qutip, "mesolve") as me,
        patch.object(sim_module.qutip, "mcsolve") as mc,
    ):

        solver_mocks = {
            Solver.MESOLVER: me,
            Solver.MCSOLVER: mc,
        }
        for solver in solver_mocks:
            for solver_mock in solver_mocks.values():
                solver_mock.reset_mock()
                solver_mock.side_effect = RuntimeError("stop after solver")

            with pytest.raises(RuntimeError, match="stop after solver"):
                qutip_config = QutipConfig(
                    observables=[StateResult(evaluation_times=[1.0])],
                    noise_model=NoiseModel(**all_noises),
                    solver=str(solver.value) if as_str else solver,
                    n_trajectories=1,
                )
                qutip_sim = QutipBackendV2(seq, config=qutip_config)
                qutip_sim.run()

            for s, s_tocall in solver_mocks.items():
                if s == solver:
                    s_tocall.assert_called_once()
                else:
                    s_tocall.assert_not_called()


def test_qutip_invalid_solver_error(seq):
    nm = NoiseModel(detuning_sigma=0.1)
    with pytest.raises(ValueError, match="'fakesolver' is not a valid Solver"):
        sim = QutipEmulator.from_sequence(
            seq,
            noise_model=nm,
            solver="fakesolver",
            n_trajectories=1,
        )
        with pytest.warns(
            DeprecationWarning,
            match="QutipEmulator is deprecated as of pulser 1.9",
        ):
            sim.run()


@pytest.mark.parametrize("min_detuning_on", [False, True])
def test_eom_limit_det(mod_device, reg, min_detuning_on):
    # If min_detuning_on, detuning_on in eom is minimal and controlled
    # beams are taken such that detuning_off < -max_abs_detuning
    # Otherwise detuning_on=max_abs_detuning, and controlled beams
    # are taken such that detuning_off > max_abs_detuning
    channels = mod_device.channels
    eom_config = channels["rydberg_global"].eom_config
    if min_detuning_on:
        assert eom_config.controlled_beams == (RydbergBeam.BLUE,)
    else:
        eom_config = dataclasses.replace(
            eom_config, controlled_beams=(RydbergBeam.RED,)
        )
        channels["rydberg_global"] = dataclasses.replace(
            channels["rydberg_global"], eom_config=eom_config
        )
        mod_device = dataclasses.replace(
            mod_device,
            channel_ids=list(channels),
            channel_objects=list(channels.values()),
        )
    seq = Sequence(reg, mod_device)
    seq.declare_channel("ryd_glob", "rydberg_global")
    seq.add(Pulse.ConstantPulse(1000, np.pi / 2, 0, 0), "ryd_glob")  # pi/2
    # Z rotations
    max_abs_det = seq.declared_channels["ryd_glob"].max_abs_detuning
    detuning_on = -max_abs_det if min_detuning_on else max_abs_det
    seq.enable_eom_mode(
        "ryd_glob", np.pi, detuning_on, correct_phase_drift=True
    )
    det_off = seq._schedule["ryd_glob"].eom_blocks[-1].detuning_off
    assert det_off < detuning_on if min_detuning_on else det_off > detuning_on
    seq.add_eom_pulse("ryd_glob", 1000, 0)
    seq.delay(500, "ryd_glob")
    seq.modify_eom_setpoint(
        "ryd_glob", np.pi / 2, 0, 0, correct_phase_drift=True
    )
    seq.add_eom_pulse("ryd_glob", 1000, 0)  # pi/2
    # Check that simulation runs
    np.random.seed(123)
    sim = QutipEmulator.from_sequence(seq)
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        res = sim.run()
    final_state = res.sample_final_state()
    if min_detuning_on:
        assert final_state == {
            "000": 850,
            "100": 53,
            "001": 46,
            "010": 42,
            "101": 9,
        }
    else:
        assert final_state == {"000": 879, "010": 49, "100": 40, "001": 32}
    # Also with noisy detuning
    sim = QutipEmulator.from_sequence(
        seq, noise_model=NoiseModel(detuning_sigma=0.1), n_trajectories=1
    )
    with pytest.warns(
        DeprecationWarning,
        match="QutipEmulator is deprecated as of pulser 1.9",
    ):
        sim.run()
