import unittest
import numpy as np

from qstnet.scenarios import build_default_scenarios
from qstnet.backends.dm_backend import DensityMatrixBackend
from qstnet.episode import run_episode
from qstnet.policies.base import PolicyRunner, ExplorationSchedule, TemperatureSchedule
from qstnet.policies.uniform import UniformPolicy
from qstnet.metrics import fidelity

class TestCore(unittest.TestCase):
    def test_fidelity_identity(self):
        rho = np.eye(2, dtype=complex)/2
        self.assertAlmostEqual(fidelity(rho, rho), 1.0, places=6)

    def test_single_qubit_uniform(self):
        scen = build_default_scenarios()["SingleNode"]
        be = DensityMatrixBackend(rho=scen.rho_physical, seed=123)
        pol = PolicyRunner(UniformPolicy(),
                           explore=ExplorationSchedule(eps0=0.0, eps_min=0.0),
                           temp=TemperatureSchedule())
        res = run_episode(be, scen, pol, budget=1500, init_shots=2, batch_size=25, recon="linear",
                          track_history=False)
        # With 1500 shots on a 1-qubit state, fidelity should be very high.
        self.assertGreater(res.F_est_target, 0.97)

if __name__ == "__main__":
    unittest.main()
