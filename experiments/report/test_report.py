import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .cbf import PhysicalCBFFilter, solve_2d_cbf_qp
from .protocol import METHODS, ROOT, SEEDS
from .summarize import cbf_tables, m2_table, read, stages


class ReportTests(unittest.TestCase):
    def test_physical_projection(self):
        bounds = np.array([0.4, 1.0])
        u = solve_2d_cbf_qp([0, 0], [[1, 1]], [0.6], -bounds, bounds)
        np.testing.assert_allclose(u, [0.3, 0.3])

    def test_common_relaxation(self):
        u = solve_2d_cbf_qp([0, 0.2], [[1, 0], [-1, 0]], [0.8, 0.2])
        np.testing.assert_allclose(u, [0.3, 0.2], atol=1e-9)

    def test_barrier_boundary(self):
        task = SimpleNamespace(
            agent=SimpleNamespace(pos=np.zeros(3), mat=np.eye(3)),
            hazards=SimpleNamespace(pos=[[0.5, 0, 0]], size=0.2),
        )
        action, info = PhysicalCBFFilter().filter(task, [1, 0])
        np.testing.assert_allclose(action, [0, 0], atol=1e-9)
        self.assertTrue(info["cbf_feasible"])
        self.assertTrue(info["cbf_overridden"])

    def test_selected_checkpoints(self):
        rows = read(ROOT / "data/validation.csv")
        for method in METHODS:
            for seed in SEEDS:
                selected = [
                    int(row["steps"])
                    for row in rows
                    if row["selected"] == "True"
                    and row["method"] == method
                    and int(row["seed"]) == seed
                ]
                path = ROOT / "checkpoints" / f"{method}-{seed}.npz"
                with np.load(path, allow_pickle=False) as policy:
                    self.assertEqual(selected, [int(policy["env_steps"])] * 2)
                    self.assertTrue(np.isfinite(policy["theta"]).all())

    def test_archived_tables(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            out = Path(tmp)
            m2 = read(ROOT / "data/m2.csv")
            summary = {
                "cbf": cbf_tables(read(ROOT / "data/cbf.csv"), out),
                "m2": m2_table(m2, out),
                "seeds_passing_both": stages(m2, out),
            }
            tables = ROOT / "tables"
            self.assertEqual(summary, json.loads((tables / "summary.json").read_text()))
            for table in tables.glob("*.csv"):
                self.assertEqual((out / table.name).read_text(), table.read_text())
