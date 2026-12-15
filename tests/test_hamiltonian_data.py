import re
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import pulser
import pulser.math as pm
from pulser._hamiltonian_data.hamiltonian_data import (
    HamiltonianData,
    _generate_detuning_fluctuations,
    _noisy_register,
    _register_sigma_xy_z,
    has_shot_to_shot_except_spam,
)
from pulser.channels.dmm import DMM
from pulser.devices import AnalogDevice, MockDevice
from pulser.sampler import sample

from .test_sequence_sampler import seq_rydberg, seq_with_SLM


def test_sigma_register_xy_z():
    temperature = 15.0
    trap_waist = 1.0
    trap_depth = 150.0
    sigma_xy, sigma_z = _register_sigma_xy_z(
        temperature, trap_waist, trap_depth
    )
    assert 0.158 == pytest.approx(sigma_xy, abs=1e-2)
    assert 0.826 == pytest.approx(sigma_z, abs=1e-2)


@pytest.mark.parametrize(
    "register2D",
    [
        True,
        False,
    ],
)
def test_noisy_register(register2D) -> None:
    """Testing noisy_register function in case 2D and 3D register."""
    if register2D:
        qdict = {
            "q0": pm.AbstractArray(np.array([-15.0, 0.0])),
            "q1": pm.AbstractArray(np.array([-5.0, 0.0])),
            "q2": pm.AbstractArray(np.array([5.0, 0.0])),
            "q3": pm.AbstractArray(np.array([15.0, 0.0])),
        }
    else:
        qdict = {
            "q0": pm.AbstractArray(np.array([-15.0, 0.0, 0.0])),
            "q1": pm.AbstractArray(np.array([-5.0, 0.0, 0.0])),
            "q2": pm.AbstractArray(np.array([5.0, 0.0, 0.0])),
            "q3": pm.AbstractArray(np.array([15.0, 0.0, 0.0])),
        }

    # Predefined deterministic noise
    fake_normal_xy_noise = np.array(
        [
            [0.1, -0.1],
            [0.2, -0.2],
            [0.3, -0.3],
            [0.5, -0.5],
        ]
    )
    fake_normal_z_noise = np.array([0.05, 0.07, 0.09, 0.11])

    mock_noise_model = MagicMock(
        spec=pulser.NoiseModel
    )  # generic NoiseModel class
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data._register_sigma_xy_z",
        return_value=(0.13, 0.8),
    ):
        with patch("numpy.random.normal") as mock_normal:
            # moke the noise generation
            mock_normal.side_effect = [
                fake_normal_xy_noise,
                fake_normal_z_noise,
            ]
            result = _noisy_register(qdict, mock_noise_model)
    expected_positions = {
        "q0": np.array([-15.0 + 0.1, 0.0 - 0.1, 0.05]),
        "q1": np.array([-5.0 + 0.2, 0.0 - 0.2, 0.07]),
        "q2": np.array([5.0 + 0.3, 0.0 - 0.3, 0.09]),
        "q3": np.array([15.0 + 0.5, 0.0 - 0.5, 0.11]),
    }
    for q in qdict:
        np.testing.assert_array_almost_equal(
            result.qubits[q], expected_positions[q]
        )


@pytest.mark.parametrize(
    "register2D",
    [
        True,
        False,
    ],
)
def test_noisy_register_torch(register2D):
    torch = pytest.importorskip("torch")
    if register2D:
        qdict = {
            "q0": pm.AbstractArray(
                torch.tensor([-15.0, 0.0], requires_grad=True)
            ),
            "q1": pm.AbstractArray(
                torch.tensor([-5.0, 0.0], requires_grad=True)
            ),
            "q2": pm.AbstractArray(
                torch.tensor([5.0, 0.0], requires_grad=True)
            ),
            "q3": pm.AbstractArray(
                torch.tensor([15.0, 0.0], requires_grad=True)
            ),
        }
    else:
        qdict = {
            "q0": pm.AbstractArray(
                torch.tensor([-15.0, 0.0, 0.0], requires_grad=True)
            ),
            "q1": pm.AbstractArray(
                torch.tensor([-5.0, 0.0, 0.0], requires_grad=True)
            ),
            "q2": pm.AbstractArray(
                torch.tensor([5.0, 0.0, 0.0], requires_grad=True)
            ),
            "q3": pm.AbstractArray(
                torch.tensor([15.0, 0.0, 0.0], requires_grad=True)
            ),
        }

    # Predefined deterministic noise
    fake_normal_xy_noise = torch.tensor(
        [
            [0.1, -0.1],
            [0.2, -0.2],
            [0.3, -0.3],
            [0.5, -0.5],
        ]
    )
    fake_normal_z_noise = torch.tensor([[0.05], [0.07], [0.09], [0.11]])

    mock_noise_model = MagicMock(
        spec=pulser.NoiseModel
    )  # generic NoiseModel class
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data._register_sigma_xy_z",
        return_value=(0.13, 0.8),
    ):
        with patch("numpy.random.normal") as mock_normal:
            # moke the noise generation
            mock_normal.side_effect = [
                fake_normal_xy_noise,
                fake_normal_z_noise,
            ]
            result = _noisy_register(qdict, mock_noise_model)
    expected_positions = {
        "q0": torch.tensor(
            [-15.0 + 0.1, 0.0 - 0.1, 0.05], dtype=pm.torch.float64
        ),
        "q1": torch.tensor(
            [-5.0 + 0.2, 0.0 - 0.2, 0.07], dtype=pm.torch.float64
        ),
        "q2": torch.tensor(
            [5.0 + 0.3, 0.0 - 0.3, 0.09], dtype=pm.torch.float64
        ),
        "q3": torch.tensor(
            [15.0 + 0.5, 0.0 - 0.5, 0.11], dtype=pm.torch.float64
        ),
    }
    for q in qdict:
        assert torch.allclose(result.qubits[q]._array, expected_positions[q])
    g = torch.autograd.grad(result.qubits["q0"]._array[0], qdict["q0"]._array)[
        0
    ]
    assert g.shape == qdict["q0"]._array.shape


def test_init_errors(helpers):
    seq = seq_with_SLM("rydberg_global")
    seq_samples = sample(seq)
    register = pulser.Register.square(3, spacing=6, prefix="")
    with pytest.raises(
        TypeError,
        match=re.escape(
            "The provided samples must be an instance of "
            "'SequenceSamples', not <class 'NoneType'>. Got None."
        ),
    ):
        HamiltonianData(None, None, None, None, None)

    with pytest.raises(
        TypeError,
        match=re.escape(
            "'device' must be an instance of 'BaseDevice', not "
            "<class 'NoneType'>. Got None."
        ),
    ):
        HamiltonianData(seq_samples, None, None, None, None)

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Samples use an SLM mask but device 'AnalogDevice' does not "
            "support one."
        ),
    ):
        HamiltonianData(
            seq_samples, seq.register, pulser.AnalogDevice, None, None
        )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "The ids of qubits targeted in the SLM mask must be defined in "
            "the register; SLM mask targets {'batman'}. Among them, "
            "{'batman'} not in ['0', '1', '2', '3', '4', '5', '6', '7', '8']."
        ),
    ):
        HamiltonianData(
            seq_samples, register, pulser.DigitalAnalogDevice, None, None
        )

    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "The ids of qubits targeted by Local channel 'ch1' must be "
                "defined in the register; Channel targets "
            )
            + helpers.any_order_set("q0", "q1")
            + re.escape(". Among them, ")
            + helpers.any_order_set("q0", "q1")
            + re.escape(
                " not in ['0', '1', '2', '3', '4', '5', '6', '7', '8']."
            )
        ),
    ):
        HamiltonianData(
            sample(seq_rydberg()),
            register,
            pulser.DigitalAnalogDevice,
            None,
            None,
        )

    with pytest.raises(
        ValueError,
        match=("Object None is not a valid `NoiseModel`."),
    ):
        HamiltonianData(
            seq_samples, seq.register, pulser.DigitalAnalogDevice, None, None
        )

    seq = pulser.Sequence(register, pulser.AnalogDevice)
    seq.declare_channel("ch0", "rydberg_global")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "SequenceSamples is empty; none of its channels ['ch0'] have any "
            "samples."
        ),
    ):
        HamiltonianData(sample(seq), None, None, None, None)

    seq = seq_with_SLM("mw_global")
    seq_samples = sample(seq)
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
        HamiltonianData(
            seq_samples, seq.register, pulser.DigitalAnalogDevice, None, None
        )


def test_from_sequence():
    seq = seq_with_SLM("rydberg_global")
    noise_model = pulser.NoiseModel(detuning_sigma=0.5)
    samples = 5  # something that implements __eq__
    with unittest.mock.patch(
        "pulser._hamiltonian_data.hamiltonian_data.sampler.sample"
    ) as mock_sample:
        with unittest.mock.patch(
            "pulser._hamiltonian_data.hamiltonian_data.HamiltonianData."
            "__init__"
        ) as mock_init:
            mock_init.return_value = None
            mock_sample.return_value = samples
            HamiltonianData.from_sequence(
                seq, noise_model=noise_model, n_trajectories=1
            )
            mock_init.assert_called_once_with(
                samples, seq.register, seq.device, noise_model, 1
            )

    with pytest.raises(
        TypeError,
        match=re.escape(
            "'sequence' must be an instance of 'Sequence', not "
            "<class 'NoneType'>. Got None."
        ),
    ):
        HamiltonianData.from_sequence(None)

    seq._building = False
    with pytest.raises(
        ValueError,
        match=(
            "The provided sequence needs to be built to be simulated. "
            r"Call `Sequence.build\(\)` with the necessary parameters."
        ),
    ):
        HamiltonianData.from_sequence(seq)

    seq._building = True
    sched = seq._schedule
    seq._schedule = None
    with pytest.raises(
        ValueError, match="The provided sequence has no declared channels."
    ):
        HamiltonianData.from_sequence(seq)
    seq._schedule = sched

    with pytest.raises(
        NotImplementedError,
        match=(
            "Simulation of sequences combining an SLM mask "
            "and output modulation is not supported."
        ),
    ):
        HamiltonianData.from_sequence(seq, with_modulation=True)

    with pytest.raises(
        ValueError,
        match="No instructions given for the channels in the sequence.",
    ):
        seq2 = pulser.Sequence(seq.register, seq.device)
        seq2.declare_channel("ch0", "rydberg_global")
        HamiltonianData.from_sequence(seq2)

    ham = HamiltonianData.from_sequence(
        seq, noise_model=noise_model, n_trajectories=1
    )
    noiseless = ham.samples.to_nested_dict(all_local=True)
    full = ham.noisy_samples.__next__().samples.to_nested_dict()
    diff = (
        noiseless["Local"]["ground-rydberg"]["superman"]["det"]
        - full["Local"]["ground-rydberg"]["superman"]["det"]
    )
    assert not np.any(np.isclose(diff, np.zeros_like(diff)))
    assert np.all(
        np.isclose(
            noiseless["Local"]["ground-rydberg"]["batman"]["det"]
            - full["Local"]["ground-rydberg"]["batman"]["det"],
            diff,
        )
    )


def test_int_qubit_ids():
    # see MR #938
    q_dict = {
        0: [-4.0, 0.0],
        1: [4.0, 0.0],
    }
    with pytest.deprecated_call():
        reg = pulser.Register(q_dict)
    seq = pulser.Sequence(reg, pulser.MockDevice)

    seq.declare_channel("ch0", "rydberg_global")

    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(200, np.pi / 5), 0.0, 0.0
        ),
        "ch0",
    )
    noise_model = pulser.NoiseModel(detuning_sigma=0.5)

    ham = HamiltonianData.from_sequence(
        seq, noise_model=noise_model, n_trajectories=1
    )

    # this should not error
    ham.noisy_samples


def test_register():
    seq = seq_with_SLM("rydberg_global")
    ham = HamiltonianData.from_sequence(seq)
    assert ham.register == seq.register


def test_bad_atoms():
    seq = seq_with_SLM("rydberg_global")
    noise = pulser.NoiseModel(state_prep_error=1.0)
    ham = HamiltonianData.from_sequence(
        seq, noise_model=noise, n_trajectories=1
    )
    for key in seq.register.qubit_ids:
        assert ham.noise_trajectories[0].trajectory.bad_atoms[key]


@pytest.mark.parametrize("channel_type", ["rydberg_global", "mw_global"])
def test_interaction_matrix(channel_type):
    q_dict = {
        "batman": [-4.0, 0.0],
        "superman": [4.0, 0.0],
    }
    reg = pulser.Register(q_dict)
    seq = pulser.Sequence(reg, pulser.MockDevice)

    seq.declare_channel("ch0", channel_type)

    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(200, np.pi / 5), 0.0, 0.0
        ),
        "ch0",
    )
    ham = HamiltonianData.from_sequence(seq)

    if channel_type == "rydberg_global":
        interaction_size = ham._device.interaction_coeff / 8**6
        assert np.allclose(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            ),
            np.array([[0.0, interaction_size], [interaction_size, 0.0]]),
        )
    elif channel_type == "mw_global":
        interaction_size_xy = ham._device.interaction_coeff_xy / 8**3
        interaction_size_ryd = ham._device.interaction_coeff / 8**6
        assert np.allclose(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            ),
            np.array(
                [
                    [[0.0, interaction_size_xy], [interaction_size_xy, 0.0]],
                    [[0.0, interaction_size_ryd], [interaction_size_ryd, 0.0]],
                ]
            ),
        )
    else:
        assert False


@pytest.mark.parametrize("channel_type", ["rydberg_global", "mw_global"])
def test_interaction_matrix_torch(channel_type):
    torch = pytest.importorskip("torch")
    q_dict = {
        "batman": torch.tensor(
            [-4.0, 0.0], dtype=torch.float64, requires_grad=True
        ),
        "superman": torch.tensor(
            [4.0, 0.0], dtype=torch.float64, requires_grad=True
        ),
    }
    reg = pulser.Register(q_dict)
    seq = pulser.Sequence(reg, pulser.MockDevice)

    seq.declare_channel("ch0", channel_type)

    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(200, np.pi / 5), 0.0, 0.0
        ),
        "ch0",
    )
    ham = HamiltonianData.from_sequence(seq)
    if channel_type == "rydberg_global":
        interaction_size = ham._device.interaction_coeff / 8**6
        assert torch.allclose(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            ),
            torch.tensor(
                [[0.0, interaction_size], [interaction_size, 0.0]],
                dtype=torch.float64,
            ),
        )
        gr = torch.autograd.grad(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            )[0, 0, 1],
            q_dict["superman"],
        )
        assert torch.allclose(
            gr[0],
            torch.tensor(
                [-6 * ham._device.interaction_coeff / 8**7, 0.0],
                dtype=torch.float64,
            ),
        )
    elif channel_type == "mw_global":
        interaction_size_xy = ham._device.interaction_coeff_xy / 8**3
        interaction_size_ryd = ham._device.interaction_coeff / 8**6
        assert torch.allclose(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            ),
            torch.tensor(
                [
                    [[0.0, interaction_size_xy], [interaction_size_xy, 0.0]],
                    [[0.0, interaction_size_ryd], [interaction_size_ryd, 0.0]],
                ],
                dtype=torch.float64,
            ),
        )
        gr = torch.autograd.grad(
            ham._interaction_matrix(
                ham.noise_trajectories[0].trajectory.register
            )[0, 0, 1],
            q_dict["superman"],
        )
        assert torch.allclose(
            gr[0],
            torch.tensor(
                [-3 * ham._device.interaction_coeff_xy / 8**4, 0.0],
                dtype=torch.float64,
            ),
        )
    else:
        assert False


def test_noisy_interaction_matrix():
    np.random.seed(0xDEADBEEF)
    q_dict = {
        "batman": [-4.0, 0.0],
        "superman": [4.0, 0.0],
        "ironman": [0.0, 4.0],
        "aquaman": [0.0, -4.0],
    }
    reg = pulser.Register(q_dict)
    seq = pulser.Sequence(reg, pulser.AnalogDevice)

    seq.declare_channel("ch0", "rydberg_global")

    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(200, np.pi / 5), 0.0, 0.0
        ),
        "ch0",
    )
    noise = pulser.NoiseModel(state_prep_error=0.5)
    ham = HamiltonianData.from_sequence(
        seq, noise_model=noise, n_trajectories=1
    )

    assert ham.noise_trajectories[0].trajectory.bad_atoms == {
        "batman": True,
        "superman": False,
        "ironman": False,
        "aquaman": True,
    }

    assert len(ham.noisy_interaction_matrices) == 1
    actual = ham.noisy_interaction_matrices[0]._array
    assert np.allclose(
        actual,
        np.array(
            [
                [0.0000, 0.0000, 0.0000, 0.0000],
                [0.0000, 0.0000, 26.4198, 0.0000],
                [0.0000, 26.4198, 0.0000, 0.0000],
                [0.0000, 0.0000, 0.0000, 0.0000],
            ]
        ).reshape(1, 4, 4),
    )
    assert (
        actual[0, 1, 2]
        == ham._interaction_matrix(
            ham.noise_trajectories[0].trajectory.register
        )[0, 1, 2]
    )


def test_noisy_interaction_matrix_torch():
    np.random.seed(0xDEADBEEF)
    torch = pytest.importorskip("torch")
    q_dict = {
        "batman": torch.tensor([-4.0, 0.0], dtype=torch.float64),
        "superman": torch.tensor([4.0, 0.0], dtype=torch.float64),
        "ironman": torch.tensor([0.0, 4.0], dtype=torch.float64),
        "aquaman": torch.tensor([0.0, -4.0], dtype=torch.float64),
    }
    reg = pulser.Register(q_dict)
    seq = pulser.Sequence(reg, pulser.AnalogDevice)

    seq.declare_channel("ch0", "rydberg_global")

    seq.add(
        pulser.Pulse.ConstantDetuning(
            pulser.BlackmanWaveform(200, np.pi / 5), 0.0, 0.0
        ),
        "ch0",
    )
    noise = pulser.NoiseModel(state_prep_error=0.5)
    ham = HamiltonianData.from_sequence(
        seq, noise_model=noise, n_trajectories=1
    )
    assert ham.noise_trajectories[0].trajectory.bad_atoms == {
        "batman": True,
        "superman": False,
        "ironman": False,
        "aquaman": True,
    }
    assert len(ham.noisy_interaction_matrices) == 1
    actual = ham.noisy_interaction_matrices[0]._array
    assert torch.allclose(
        actual,
        torch.tensor(
            [
                [0.0000, 0.0000, 0.0000, 0.0000],
                [0.0000, 0.0000, 26.4198, 0.0000],
                [0.0000, 26.4198, 0.0000, 0.0000],
                [0.0000, 0.0000, 0.0000, 0.0000],
            ],
            dtype=torch.float64,
        ).reshape(1, 4, 4),
    )

    assert (
        actual[0, 1, 2]
        == ham._interaction_matrix(
            ham.noise_trajectories[0].trajectory.register
        )[0, 1, 2]
    )


def test_noise_hf_detuning_generation():
    def original_formula_gen_noise(psd, freqs, times, phases):
        """Compute δ_hf(t).

        Args:
            psd : in Hz²/Hz
            freqs : in Hz
            times : in µs, is converted to seconds inside
            phases : phase offsets
        """
        hf_detun = np.zeros_like(times)
        times *= 1e-3  # ns -> µs
        for i, s in enumerate(psd[1:]):
            df = freqs[i + 1] - freqs[i]
            hf_detun += np.sqrt(2 * df * s) * np.cos(
                freqs[i + 1] * times + phases[i]
            )
        return hf_detun

    psd = [1, 2, 3]
    freqs = [3, 4, 5]
    times = np.arange(0, 10, 0.1)
    phases = np.random.uniform(0, 2 * np.pi, size=(2,))

    noise_m = pulser.NoiseModel(detuning_hf_psd=psd, detuning_hf_omegas=freqs)
    hf_det = _generate_detuning_fluctuations(noise_m, 0.0, phases, times)
    hd_det_expected = original_formula_gen_noise(psd, freqs, times, phases)

    assert np.allclose(hf_det, hd_det_expected)
    assert hf_det.size == times.size


@pytest.mark.parametrize(
    "noise_data, expected",
    [
        (dict(noise_types="doppler"), True),
        (dict(noise_types="amplitude", amp_sigma=1), True),
        (dict(noise_types="amplitude", amp_sigma=0), False),
        (dict(noise_types="detuning"), True),
        (dict(noise_types="register"), True),
        (dict(noise_types="dmm_sigma"), True),
        (dict(noise_types="SPAM"), False),
        (dict(noise_types="other"), False),
        (dict(noise_types={"other", "doppler"}), True),
    ],
    ids=[
        "doppler",
        "amplitude!=0",
        "amplitude=0",
        "detuning",
        "register",
        "dmm_sigma",
        "SPAM",
        "not shot to shot noise",
        "doppler + other noise",
    ],
)
def test_has_shot_to_shot_except_spam(noise_data, expected):
    fake_noise_model = SimpleNamespace(**noise_data)
    assert has_shot_to_shot_except_spam(fake_noise_model) is expected


@pytest.mark.parametrize(
    "noise_params",
    [
        {"temperature": 20},
        {"detuning_sigma": 0.5},
        {"detuning_hf_psd": [0.1, 0.2], "detuning_hf_omegas": [1.0, 2.0]},
        {"amp_sigma": 0.2},
        {"laser_waist": 20},
        {"temperature": 20, "detuning_sigma": 0.5, "amp_sigma": 0.2},
    ],
    ids=[
        "doppler",
        "detuning",
        "hf-detuning",
        "amplitude",
        "waist",
        "combined",
    ],
)
def test_zero_dmm_does_not_change_laser_noise(noise_params) -> None:
    """A zero DMM must not change laser noise or its random draws."""
    register = pulser.Register({"q0": (0, 0), "q1": (10, 0)})
    device = replace(
        AnalogDevice.to_virtual(),
        dmm_objects=(DMM(),),
        reusable_channels=True,
    )
    seq = pulser.Sequence(register, device)
    seq.declare_channel("rydberg", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, 0, 0), "rydberg")
    noise_model = pulser.NoiseModel(**noise_params)
    np.random.seed(123)
    reference = HamiltonianData.from_sequence(
        seq, noise_model=noise_model, n_trajectories=3
    )

    seq.config_detuning_map(
        register.define_detuning_map({"q0": 1.0, "q1": 0.0}), "dmm_0"
    )
    seq.add_dmm_detuning(pulser.ConstantWaveform(100, 0), "dmm_0")
    np.random.seed(123)
    with_dmm = HamiltonianData.from_sequence(
        seq, noise_model=noise_model, n_trajectories=3
    )

    for expected, actual in zip(
        reference.noisy_samples, with_dmm.noisy_samples
    ):
        reference_local = expected.samples.to_nested_dict(all_local=True)[
            "Local"
        ]["ground-rydberg"]
        actual_local = actual.samples.to_nested_dict(all_local=True)["Local"][
            "ground-rydberg"
        ]
        for qid in register.qubit_ids:
            for quantity in ("amp", "det", "phase"):
                np.testing.assert_allclose(
                    actual_local[qid][quantity], reference_local[qid][quantity]
                )


def test_dmm_intensity_noise_remains_separate_from_laser_noise() -> None:
    """DMM fluctuations scale only the weighted light shift, not the drive."""
    register = pulser.Register({"q0": (0, 0), "q1": (10, 0)})
    device = replace(
        AnalogDevice.to_virtual(),
        dmm_objects=(DMM(),),
        reusable_channels=True,
    )
    seq = pulser.Sequence(register, device)
    seq.declare_channel("rydberg", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, 0, 0), "rydberg")
    seq.config_detuning_map(
        register.define_detuning_map({"q0": 1.0, "q1": 0.5}), "dmm_0"
    )
    seq.add_dmm_detuning(pulser.ConstantWaveform(100, -5), "dmm_0")
    np.random.seed(456)
    ham = HamiltonianData.from_sequence(
        seq,
        noise_model=pulser.NoiseModel(
            temperature=20,
            amp_sigma=0.1,
            detuning_sigma=0.5,
            laser_waist=20,
            dmm_sigma=0.2,
        ),
        n_trajectories=1,
    )
    traj = ham.noise_trajectories[0].trajectory
    assert traj.amp_fluctuations["dmm_0"] == 1.0
    assert traj.det_fluctuations["dmm_0"] == 0.0
    np.testing.assert_array_equal(traj.det_phases["dmm_0"], 0.0)

    samples = next(ham.noisy_samples).samples.to_nested_dict(all_local=True)[
        "Local"
    ]["ground-rydberg"]
    for qid, weight, waist_factor in [
        ("q0", 1.0, 1.0),
        ("q1", 0.5, np.exp(-0.25)),
    ]:
        np.testing.assert_allclose(
            samples[qid]["det"],
            -5 * weight * traj.dmm_det_fluctuation["dmm_0"]
            + traj.doppler_detune[qid]
            + traj.det_fluctuations["rydberg"],
        )
        np.testing.assert_allclose(
            samples[qid]["amp"],
            traj.amp_fluctuations["rydberg"] * waist_factor,
        )


@pytest.mark.parametrize("addressing", ["Global", "Local"])
@pytest.mark.parametrize(
    "noise_params",
    [
        {"amp_sigma": 0.2},
        {"laser_waist": 20},
        {"amp_sigma": 0.2, "laser_waist": 20},
    ],
    ids=["fluctuation", "waist", "combined"],
)
def test_overlapping_channels_scale_their_own_amplitude(
    addressing, noise_params
):
    """Noise scales each drive before adding overlapping contributions."""
    register = pulser.Register({"q0": (0, 0), "q1": (10, 0)})
    global_channel = replace(
        MockDevice.channels["rydberg_global"], propagation_dir=(0.0, 1.0, 0.0)
    )
    other_channel = (
        replace(global_channel, propagation_dir=(1.0, 0.0, 0.0))
        if addressing == "Global"
        else MockDevice.channels["rydberg_local"]
    )
    device = replace(
        MockDevice,
        channel_ids=("global", "other"),
        channel_objects=(global_channel, other_channel),
    )
    seq = pulser.Sequence(register, device)
    seq.declare_channel("first", "global")
    seq.declare_channel(
        "second",
        "other",
        initial_target="q1" if addressing == "Local" else None,
    )
    seq.add(pulser.Pulse.ConstantPulse(120, 1, 0, 0), "first")
    seq.delay(40, "second")
    seq.add(
        pulser.Pulse.ConstantPulse(80, 2, 0, 0), "second", protocol="no-delay"
    )
    np.random.seed(789)
    ham = HamiltonianData.from_sequence(
        seq, noise_model=pulser.NoiseModel(**noise_params), n_trajectories=3
    )
    shots = list(ham.noisy_samples)
    assert sum(shot.reps for shot in shots) == 3
    for shot in shots:
        traj = shot.trajectory
        local = shot.samples.to_nested_dict(all_local=True)["Local"][
            "ground-rydberg"
        ]
        for qid, radius in [("q0", 0.0), ("q1", 10.0)]:
            waist = (
                np.exp(-((radius / 20) ** 2))
                if "laser_waist" in noise_params
                else 1.0
            )
            expected = np.full(120, traj.amp_fluctuations["first"] * waist)
            if addressing == "Global" or qid == "q1":
                expected[40:] += 2 * traj.amp_fluctuations["second"]
            np.testing.assert_allclose(local[qid]["amp"], expected)
            np.testing.assert_array_equal(local[qid]["det"], 0.0)
            np.testing.assert_array_equal(local[qid]["phase"], 0.0)


def test_suppressed_large_drive_keeps_the_other_channel():
    """A suppressed drive must not erase a much smaller overlapping drive."""
    seq = pulser.Sequence(pulser.Register({"q0": (0, 0)}), MockDevice)
    seq.declare_channel("large", "rydberg_global")
    seq.declare_channel("small", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1e16, 0, 0), "large")
    seq.add(
        pulser.Pulse.ConstantPulse(100, 1, 0, 0), "small", protocol="no-delay"
    )
    ham = HamiltonianData.from_sequence(
        seq, noise_model=pulser.NoiseModel(amp_sigma=0.2)
    )
    traj = replace(
        ham.noise_trajectories[0].trajectory,
        amp_fluctuations={"large": 0.0, "small": 1.0},
    )
    local = ham._sample_with_trajectory(traj).to_nested_dict(all_local=True)[
        "Local"
    ]
    np.testing.assert_array_equal(local["ground-rydberg"]["q0"]["amp"], 1.0)


def test_amplitude_noise_preserves_aggregate_precision():
    """Float32 input samples must still be scaled at aggregate precision."""
    seq = pulser.Sequence(pulser.Register({"q0": (0, 0)}), MockDevice)
    seq.declare_channel("drive", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, 0, 0), "drive")
    samples = sample(seq)
    amplitude = np.float32(1.234567)
    channel = replace(
        samples.samples_list[0],
        amp=pm.AbstractArray(np.full(100, amplitude, dtype=np.float32)),
    )
    ham = HamiltonianData(
        replace(samples, samples_list=[channel]),
        seq.register,
        seq.device,
        pulser.NoiseModel(amp_sigma=0.2),
        n_trajectories=1,
    )
    factor = 1.234567890123
    traj = replace(
        ham.noise_trajectories[0].trajectory,
        amp_fluctuations={"drive": factor},
    )
    actual = ham._sample_with_trajectory(traj).to_nested_dict(all_local=True)[
        "Local"
    ]
    np.testing.assert_allclose(
        actual["ground-rydberg"]["q0"]["amp"],
        np.float64(amplitude) * factor,
        rtol=1e-14,
        atol=0,
    )


def test_amplitude_noise_keeps_bad_atoms_dark():
    """Rebuilding amplitudes must preserve SPAM zeroing."""
    seq = pulser.Sequence(
        pulser.Register({"q0": (0, 0), "q1": (10, 0)}), MockDevice
    )
    seq.declare_channel("drive", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, 0, 0), "drive")
    ham = HamiltonianData.from_sequence(
        seq, noise_model=pulser.NoiseModel(amp_sigma=0.2)
    )
    traj = replace(
        ham.noise_trajectories[0].trajectory,
        bad_atoms={"q0": True, "q1": False},
    )
    actual = ham._sample_with_trajectory(traj).to_nested_dict(all_local=True)[
        "Local"
    ]
    np.testing.assert_array_equal(actual["ground-rydberg"]["q0"]["amp"], 0.0)
    np.testing.assert_allclose(
        actual["ground-rydberg"]["q1"]["amp"], traj.amp_fluctuations["drive"]
    )


def test_dmm_detuning():
    np.random.seed(0xDEADBEEF)
    coordinates = [(0.0, 0.0), (0.0, 5.0)]
    slm_weights = [1.0, 0.5]
    dmm_detuning = -10
    detuning = -1

    register = pulser.Register.from_coordinates(coordinates, prefix="q")

    detuning_map = register.define_detuning_map(
        {f"q{idx}": weight for idx, weight in enumerate(slm_weights)}
    )

    mock_device = replace(
        AnalogDevice.to_virtual(),
        dmm_objects=(DMM(),),
        reusable_channels=True,
    )

    seq = pulser.Sequence(register, mock_device)
    seq.declare_channel("ch0", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantPulse(
            duration=100,
            amplitude=1,
            detuning=detuning,
            phase=0,
        ),
        "ch0",
    )

    seq.config_detuning_map(detuning_map, "dmm_0")
    seq.add_dmm_detuning(
        pulser.pulse.ConstantWaveform(duration=100, value=dmm_detuning),
        "dmm_0",
    )

    ham_no_noise = HamiltonianData.from_sequence(
        seq,
        n_trajectories=1,
    )

    traj_no_noise = ham_no_noise.noise_trajectories[0].trajectory
    noiseless_sample = ham_no_noise._sample_with_trajectory(
        traj_no_noise
    ).to_nested_dict(all_local=True)

    ham_noisy = HamiltonianData.from_sequence(
        seq,
        noise_model=pulser.NoiseModel(dmm_sigma=0.5),
        n_trajectories=1,
    )

    traj_noise = ham_noisy.noise_trajectories[0].trajectory
    assert isinstance(traj_noise.dmm_det_fluctuation, dict)

    dmm_fluct = traj_noise.dmm_det_fluctuation["dmm_0"]
    assert not np.isclose(dmm_fluct, 1.0)
    assert dmm_fluct >= 0

    noisy_samples = ham_noisy._sample_with_trajectory(
        traj_noise
    ).to_nested_dict(all_local=True)

    expected_noiseless = {
        "q0": detuning + dmm_detuning * slm_weights[0],
        "q1": detuning + dmm_detuning * slm_weights[1],
    }
    expected_noisy = {
        "q0": (detuning + dmm_detuning * slm_weights[0] * dmm_fluct),
        "q1": (detuning + dmm_detuning * slm_weights[1] * dmm_fluct),
    }

    for q_id in ["q0", "q1"]:
        assert np.allclose(
            noiseless_sample["Local"]["ground-rydberg"][q_id]["det"],
            expected_noiseless[q_id],
        )
        assert np.allclose(
            noisy_samples["Local"]["ground-rydberg"][q_id]["det"],
            expected_noisy[q_id],
        )


def test_dmm_detuning_in_xy():
    np.random.seed(0xDEADBEEF)
    coordinates = [(0.0, 0.0), (0.0, 5.0)]
    weights = [1.0, 0.5]
    dmm_detuning = 10
    detuning = 1

    register = pulser.Register.from_coordinates(coordinates, prefix="q")

    detuning_map = register.define_detuning_map(
        {f"q{idx}": weight for idx, weight in enumerate(weights)}
    )

    seq = pulser.Sequence(register, MockDevice)
    seq.declare_channel("ch0", "mw_global")
    seq.add(
        pulser.Pulse.ConstantPulse(
            duration=100,
            amplitude=1,
            detuning=detuning,
            phase=0,
        ),
        "ch0",
    )

    seq.config_detuning_map(detuning_map, "dmm_1")
    seq.add_dmm_detuning(
        pulser.pulse.ConstantWaveform(duration=100, value=dmm_detuning),
        "dmm_1",
    )

    # The DMM detuning fluctuates from shot to shot
    ham_noisy = HamiltonianData.from_sequence(
        seq,
        noise_model=pulser.NoiseModel(dmm_sigma=0.5),
        n_trajectories=1,
    )
    traj_noise = ham_noisy.noise_trajectories[0].trajectory
    dmm_fluct = traj_noise.dmm_det_fluctuation["dmm_1"]
    assert not np.isclose(dmm_fluct, 1.0)
    noisy_samples = ham_noisy._sample_with_trajectory(
        traj_noise
    ).to_nested_dict(all_local=True)

    for q_id, weight in zip(["q0", "q1"], weights):
        assert np.allclose(
            noisy_samples["Local"]["XY"][q_id]["det"],
            detuning + dmm_detuning * weight * dmm_fluct,
        )

    # Each detuning map spot also leaks onto the neighbouring qubits
    spot_waist = 3.0
    ham_crosstalk = HamiltonianData.from_sequence(
        seq,
        noise_model=pulser.NoiseModel(detuning_map_spot_waist=spot_waist),
        n_trajectories=1,
    )
    crosstalk_samples = ham_crosstalk._sample_with_trajectory(
        ham_crosstalk.noise_trajectories[0].trajectory
    ).to_nested_dict(all_local=True)

    leak = np.exp(-(5.0**2) / (2 * spot_waist**2))
    expected_weights = [
        weights[0] + leak * weights[1],
        leak * weights[0] + weights[1],
    ]
    for q_id, weight in zip(["q0", "q1"], expected_weights):
        assert np.allclose(
            crosstalk_samples["Local"]["XY"][q_id]["det"],
            detuning + dmm_detuning * weight,
        )


def test_dmm_noise_is_sampled_per_trajectory() -> None:
    """Each trajectory must retain its own DMM draw in the noisy detuning."""
    register = pulser.Register({"q0": (0, 0), "q1": (10, 0)})
    device = replace(
        AnalogDevice.to_virtual(),
        dmm_objects=(DMM(),),
        reusable_channels=True,
    )
    seq = pulser.Sequence(register, device)
    seq.declare_channel("rydberg", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1, 0, 0), "rydberg")
    seq.config_detuning_map(
        register.define_detuning_map({"q0": 1.0, "q1": 0.5}), "dmm_0"
    )
    seq.add_dmm_detuning(pulser.ConstantWaveform(100, -5), "dmm_0")

    factors = [0.8, 1.1, 1.4]
    draws = iter(factors)

    def normal(loc: float, scale: float) -> float:
        return next(draws) if scale == 0.2 else loc

    with patch("numpy.random.normal", side_effect=normal):
        ham = HamiltonianData.from_sequence(
            seq,
            noise_model=pulser.NoiseModel(dmm_sigma=0.2),
            n_trajectories=len(factors),
        )

    samples = list(ham.noisy_samples)
    assert len(samples) == len(factors)
    for noisy_sample, factor in zip(samples, factors):
        local = noisy_sample.samples.to_nested_dict(all_local=True)["Local"][
            "ground-rydberg"
        ]
        np.testing.assert_allclose(local["q0"]["det"], -5 * factor)
        np.testing.assert_allclose(local["q1"]["det"], -2.5 * factor)
