"""Tests of the PyTorch parts. Skipped when PyTorch is not installed.

These could not be run where the repository was written. Run them first on your machine:

    pytest tests/test_network.py
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hsp import HestonParams, prepare_state                      # noqa: E402
from hsp import circuit as C                                     # noqa: E402
from hsp.dataset import build_training_sets, synthetic_calibrations   # noqa: E402
from hsp.network import AngleNet, infidelity, load_model, predict_angles, prepared_states, save_model  # noqa: E402
from hsp.train import train                                      # noqa: E402


def test_torch_simulator_matches_numpy():
    rng = np.random.default_rng(0)
    for n in (3, 6):
        a = rng.normal(size=(4, C.n_angles(n)))
        ref = C.simulate(a, n)
        out = prepared_states(torch.as_tensor(a), n).numpy()
        assert np.abs(out - ref).max() < 1e-12


def test_torch_gradient_matches_adjoint():
    rng = np.random.default_rng(1)
    n = 4
    a = torch.tensor(rng.normal(size=(1, C.n_angles(n))), requires_grad=True)
    t = rng.random(2 ** n); t /= np.linalg.norm(t)
    loss = infidelity(torch.as_tensor(t)[None], a, n).sum()
    loss.backward()
    f, g = C.infidelity_and_gradient(a.detach().numpy()[0], t, n)
    assert float(loss) == pytest.approx(f) and np.abs(a.grad.numpy()[0] - g).max() < 1e-10


def test_save_load_predict(tmp_path):
    model = AngleNet(6).double()
    save_model(model, tmp_path / "angle_net_n6.pt", note="test")
    loaded, meta = load_model(tmp_path / "angle_net_n6.pt")
    x = np.full(64, 1 / 8.0)
    assert meta["note"] == "test" and predict_angles(loaded, x).shape == C.angle_shape(6)
    assert np.allclose(predict_angles(loaded, x), predict_angles(model, x))


def test_train_and_prepare_with_network(tmp_path):
    build_training_sets(synthetic_calibrations(40, seed=0), tmp_path / "data", qubits=(6,), n_days=40, verbose=False)
    result = train(6, tmp_path / "data", tmp_path / "models", epochs=60, holdout=5, verbose=False)
    assert result["train"]["mean"] > 0.9 and result["holdout"]["states"] == 5
    out = prepare_state(HestonParams(0.02, 3.0, 0.03, 0.55, -0.7), available=(6,), target=1e-2,
                        models_dir=tmp_path / "models", angles_from="network")
    assert out.method == "network" and 0 <= out.fidelity_register <= 1
    refined = prepare_state(HestonParams(0.02, 3.0, 0.03, 0.55, -0.7), available=(6,), target=1e-2,
                            models_dir=tmp_path / "models", angles_from="network", refine=300)
    assert refined.method == "network+refine" and refined.fidelity_register >= out.fidelity_register - 1e-9
