import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from forge.__main__ import replay
from forge.bake import to_unity, validate
from forge.model import LIBRARY, MODEL, Model
from forge.physics import CONTACT_TOL, SKIN, Simulation, objective, project, violation
from forge.scenes import Mesh, Packs, ROOT, Settings
from forge.session import Session


class PhysicsTests(unittest.TestCase):
    def test_objective_gradient(self):
        mesh = Mesh(Settings(rows=5, cols=7, family="cross"))
        x = mesh.x0 + np.random.default_rng(22).normal(0, .013, mesh.x0.shape)
        _, g, _ = objective(mesh, x, mesh.x0, mesh.settings.dt)
        for v, axis in ((9, 0), (12, 1), (26, 2)):
            step = np.zeros_like(x)
            step[v, axis] = 1e-6
            high = objective(mesh, x + step, mesh.x0, mesh.settings.dt, False)
            low = objective(mesh, x - step, mesh.x0, mesh.settings.dt, False)
            self.assertAlmostEqual((high - low) / 2e-6, g[v, axis], places=5)

    def test_sphere_sweep_blocks_tunnelling(self):
        a = np.array([[-2., 2., 0.]])
        b = np.array([[2., 2., 0.]])
        sphere = np.array([[0., 2., 0., .5]])
        self.assertGreater(violation(a, b, sphere, sphere), .5)
        end = project(a, b, sphere, sphere)
        self.assertLess(end[0, 0], -.5)
        self.assertLessEqual(violation(a, end, sphere, sphere), CONTACT_TOL)

    def test_translating_collider_sweep(self):
        cloth = np.array([[0., 2., 0.]])
        old = np.array([[-1., 2., 0., .4]])
        new = np.array([[1., 2., 0., .4]])
        self.assertGreater(violation(cloth, cloth, old, new), .4)
        end = project(cloth, cloth, old, new)
        self.assertGreaterEqual(end[0, 0], 1.4 + SKIN)
        self.assertLessEqual(violation(cloth, end, old, new), CONTACT_TOL)

    def test_failed_steps_are_atomic(self):
        mesh = Mesh(Settings(rows=5, cols=5))
        sim = Simulation(mesh)
        sim.state.x[7] = mesh.world(0)[1][0, :3]
        state = sim.state
        result = sim.step()
        self.assertEqual(result["stop"], "failed")
        self.assertEqual(result["substeps"], 0)
        self.assertIs(sim.state, state)
        self.assertEqual(result["retries"], ["invalid_prediction"] * 3)

    def test_time_budget_is_distinct_from_iteration_budget(self):
        mesh = Mesh(Settings(rows=5, cols=5))
        fixed = Simulation(mesh, "fixed", iterations=1)
        timed = Simulation(mesh, "fixed", iterations=1, time_budget_ms=1e-9)
        self.assertEqual(fixed.step()["stop"], "iteration_budget")
        self.assertEqual(timed.step()["stop"], "time_budget")

    def test_training_and_holdout_families_are_disjoint(self):
        from forge.train import samples

        manifest = json.loads((ROOT / "evidence/protocol.json").read_bytes())
        heldout = {(row["family"], row["motion"]) for row in manifest["cases"]}
        training = {(mesh.settings.family, mesh.settings.motion) for mesh, *_ in samples(74291, 3)}
        self.assertFalse(heldout & training)


class PackageTests(unittest.TestCase):
    def test_bad_pack_uses_bundled_panel(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for name in ("index.json", "cape.json", "flag.json"):
                shutil.copy(ROOT / "packs" / name, path / name)
            (path / "cape.json").write_text("{}")
            packs = Packs(path, capacity=1)
            settings, receipt = packs.load("cape")
            self.assertEqual(settings.scene, "panel")
            self.assertIn("Checksum", receipt["fallback"])
            self.assertEqual(packs.load("flag")[0].scene, "flag")
            self.assertTrue(packs.load("flag")[1]["hit"])
            self.assertEqual(packs.load("panel")[0].scene, "panel")

    def test_model_integrity_and_shape(self):
        self.assertEqual(len(Model(library=None).arrays["float"][0]), 65)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for source in MODEL.iterdir():
                shutil.copy(source, path / source.name)
            (path / "step.int4").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Model(path, library=None)

    @unittest.skipUnless(LIBRARY.is_file(), "Build native DLL first")
    def test_c99_float_and_packed_reference(self):
        model = Model()
        rng = np.random.default_rng(406)
        x = rng.random((257, 6), dtype=np.float32) * 2
        output = np.empty(len(x), dtype=np.float32)
        for mode in ("learned", "specialized"):
            np.testing.assert_allclose(model.predict(x, mode, output), model.reference(x), atol=3e-6, rtol=0)
        for mode in ("int8", "int4"):
            packed, scales = model.arrays[mode]
            if mode == "int4":
                unpacked = np.empty(2 * len(packed), dtype=np.int8)
                unpacked[::2], unpacked[1::2] = packed & 15, packed >> 4
                unpacked[unpacked >= 8] -= 16
                unpacked = unpacked[:65]
            else:
                unpacked = packed.view(np.int8)
            parameters = unpacked * np.repeat(scales, [48, 8, 8, 1])
            np.testing.assert_allclose(model.predict(x, mode, output), model.reference(x, parameters),
                                       atol=3e-6, rtol=0)


class PlaybackTests(unittest.TestCase):
    def test_deterministic_rewind_branch_and_replay(self):
        settings, receipt = Packs().load("cape", {"rows": 5, "cols": 5})
        session = Session(settings, ["adaptive", "learned"], Model(library=None), receipt)
        drag = [19, [.23, 1.04, -.40]]
        for _ in range(8):
            session.advance(drag)
        first_clip = session.bake(0)
        session.seek(3)
        for _ in range(5):
            session.advance(drag)
        self.assertEqual(first_clip, session.bake(0))
        self.assertEqual(replay(session.report())["frames"], 9)

    def test_unity_round_trip_frame_count_orientation_and_metres(self):
        path = ROOT / "unity/Assets/Forge/CapeSample.forge.json"
        cache = json.loads(path.read_bytes())
        self.assertEqual(validate(cache)["frames"], 61)
        values, indices = to_unity(cache, 9)
        original = np.asarray(cache["frames"][9]["positions"]).reshape(-1, 3)
        np.testing.assert_array_equal(values * [1, 1, -1], original)
        np.testing.assert_array_equal(indices[:, [0, 2, 1]].flatten(), cache["triangleIndices"])
        self.assertAlmostEqual(validate(cache)["width_m"], 2.42)
        cache["frameCount"] += 1
        with self.assertRaisesRegex(ValueError, "Frame count"):
            validate(cache)


if __name__ == "__main__":
    unittest.main()
