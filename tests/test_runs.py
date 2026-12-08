"""End-to-end tests: generate scripts with the Lennard-Jones test calculator and
run them (no model file, no GPU). PLUMED tests are skipped, with the reason
printed, where PLUMED or its opes module is missing."""

import glob
import os
import shutil
import textwrap

import numpy as np

from .helpers import (TempDirTest, check, generate, make_argon_box,
                      opes_status, plumed_status, run_script, skip_unless)

# --device cpu: the LJ runs need no GPU probe (an 'auto' probe imports torch,
# whose OpenMP runtime can clash with PLUMED's in some environments).
BASE = ["--calculator", "lj", "--device", "cpu", "-s", "ar.xyz", "-T", "90",
        "--timestep", "2.0",
        "--traj-interval", "0", "--log-interval", "50",
        "--lean-traj", "lean.traj", "--lean-interval", "50",
        "--restart-frame", "restart.traj", "--seed", "1234"]


def as_restart(args, frame):
    """The same options with --restart <frame> in place of -s <structure>."""
    out = list(args)
    i = out.index("-s")
    del out[i:i + 2]
    return out + ["-r", frame]


def read_frames(path):
    from ase.io import read
    return read(path, index=":")


def lean_steps(path):
    return [frame.info["step"] for frame in read_frames(path)]


class RunTest(TempDirTest):
    def setUp(self):
        super().setUp()
        make_argon_box(self.path("ar.xyz"))

    def gen_run(self, args, workdir=None, output="run.py", extra_paths=()):
        cwd = workdir or self.tmp
        proc = generate(args, cwd, output=output)
        check(self, proc, "generation " + " ".join(args))
        proc = run_script(output, cwd, extra_paths=extra_paths)
        check(self, proc, f"run of {output}")
        return proc

    def two_dirs(self, *files):
        """Directories 'one' (a run in one go) and 'two' (a run in chunks)."""
        for name in ("one", "two"):
            os.makedirs(self.path(name))
            for f in ("ar.xyz",) + files:
                shutil.copy(self.path(f), self.path(name, f))
        return self.path("one"), self.path("two")


class RestartExactTests(RunTest):
    """2 x 200 steps with a restart against 400 steps in one go."""

    def compare(self, thermostat=None, job="nvt"):
        one, two = self.two_dirs()
        args = BASE + ["--job", job, "--restart-interval", "200"]
        if thermostat:
            args += ["--thermostat", thermostat]
        self.gen_run(args + ["-n", "400"], one)
        self.gen_run(args + ["-n", "200"], two, output="chunk1.py")
        shutil.copy(os.path.join(two, "restart.traj"),
                    os.path.join(two, "restart_step200.traj"))
        out = self.gen_run(as_restart(args, "restart.traj") + ["-n", "200"],
                           two, output="chunk2.py")
        self.assertIn("Restart frame: step 200", out.stdout)
        a = read_frames(os.path.join(one, "restart.traj"))[-1]
        b = read_frames(os.path.join(two, "restart.traj"))[-1]
        self.assertEqual((a.info["step"], b.info["step"]), (400, 400))
        return one, two, a, b

    def check_writers(self, one, two):
        steps = list(range(0, 401, 50))
        self.assertEqual(lean_steps(os.path.join(one, "lean.traj")), steps)
        self.assertEqual(lean_steps(os.path.join(two, "lean.traj")), steps)
        self.assertNotIn("momenta", read_frames(os.path.join(two, "lean.traj"))[1].arrays)
        # the first chunk's outputs are untouched; the second has its own names
        for name in ("equil.log", "last_frame.xyz", "equil_from200.log",
                     "last_frame_from200.xyz"):
            self.assertTrue(os.path.exists(os.path.join(two, name)), name)
        self.assertEqual(glob.glob(os.path.join(two, "*backup*")), [])
        with open(os.path.join(two, "equil_from200.log")) as fh:
            times = [float(line.split()[1]) for line in fh if not line.startswith("#")]
        self.assertEqual(times, [500.0, 600.0, 700.0, 800.0])

    def test_csvr_exact(self):
        one, two, a, b = self.compare("csvr")
        np.testing.assert_allclose(b.positions, a.positions, rtol=0, atol=1e-10)
        np.testing.assert_allclose(b.get_momenta(), a.get_momenta(), rtol=0, atol=1e-10)
        self.check_writers(one, two)

    def test_langevin_exact(self):
        one, two, a, b = self.compare("langevin")
        np.testing.assert_allclose(b.positions, a.positions, rtol=0, atol=1e-10)
        np.testing.assert_allclose(b.get_momenta(), a.get_momenta(), rtol=0, atol=1e-10)

    def test_nve_exact(self):
        # Velocity Verlet carries nothing but positions and momenta.
        one, two, a, b = self.compare(job="nve")
        self.assertNotIn("rng_state", b.info)
        np.testing.assert_allclose(b.positions, a.positions, rtol=0, atol=1e-10)
        np.testing.assert_allclose(b.get_momenta(), a.get_momenta(), rtol=0, atol=1e-10)
        self.check_writers(one, two)

    def test_nose_hoover_continues(self):
        # The chain's thermostat variables are not saved: the restart continues
        # the step count but not the exact trajectory (see the README).
        one, two, a, b = self.compare("nose_hoover")
        self.assertNotIn("rng_state", b.info)
        self.check_writers(one, two)


class SeedTests(RunTest):
    def final(self, seed, name):
        os.makedirs(self.path(name))
        shutil.copy(self.path("ar.xyz"), self.path(name, "ar.xyz"))
        args = [a if a != "1234" else str(seed) for a in BASE]
        self.gen_run(args + ["--thermostat", "csvr", "-n", "100"], self.path(name))
        return read_frames(self.path(name, "restart.traj"))[-1]

    def test_seed_sets_thermostat_noise(self):
        a, b, c = self.final(1, "a"), self.final(1, "b"), self.final(2, "c")
        np.testing.assert_array_equal(a.positions, b.positions)
        self.assertGreater(np.abs(a.positions - c.positions).max(), 1e-6)


class GroupTests(RunTest):
    def test_freeze_then_release(self):
        args = BASE + ["--thermostat", "csvr", "--restart-interval", "100", "-n", "100"]
        out = self.gen_run(args + ["--freeze", "0-3"], output="frozen.py")
        self.assertIn("Frozen: 4 atoms (0-3, 0-based)", out.stdout)
        frames = read_frames(self.path("lean.traj"))
        np.testing.assert_array_equal(frames[0].positions[:4], frames[-1].positions[:4])
        self.assertGreater(np.abs(frames[0].positions[4:] - frames[-1].positions[4:]).max(), 1e-3)
        frame = read_frames(self.path("restart.traj"))[-1]
        np.testing.assert_array_equal(frame.get_momenta()[:4], 0.0)
        # release: no freeze, fresh momenta for the group
        out = self.gen_run(as_restart(args, "restart.traj")
                           + ["--thermalize", "0-3"], output="release.py")
        self.assertIn("Thermalized: 4 atoms (0-3, 0-based)", out.stdout)
        frames = read_frames(self.path("lean.traj"))
        self.assertEqual(frames[-1].info["step"], 200)
        self.assertGreater(np.abs(frames[-1].positions[:4] - frames[2].positions[:4]).max(), 1e-3)

    def test_group_momentum_removed(self):
        from ase.io import read
        from cli.runtime import md_tools
        atoms = read(self.path("ar.xyz"))
        atoms.set_momenta(np.zeros((len(atoms), 3)))
        temp = md_tools.thermalize_group(atoms, [0, 1, 2, 3, 4], 300.0,
                                         np.random.default_rng(3))
        p = atoms.get_momenta()
        np.testing.assert_allclose(p[:5].sum(axis=0), 0.0, atol=1e-12)
        np.testing.assert_array_equal(p[5:], 0.0)
        self.assertTrue(50.0 < temp < 1000.0, temp)


class EventTests(RunTest):
    def test_event_written_and_run_continues(self):
        self.write("events.txt", """\
            apart  d 0 1 > 0.0 3       # always true: fires at the third check
            never  d 0 1 < 0.0 1
            """)
        out = self.gen_run(BASE + ["--thermostat", "csvr", "-n", "100",
                                   "--events", "events.txt", "--event-stride", "5",
                                   "--event-window", "20"])
        self.assertIn("[event] apart fired at step 10", out.stdout)
        frames = read_frames(self.path("events", "event_10.traj"))
        self.assertEqual([f.info["step"] for f in frames], [0, 5, 10])
        self.assertTrue(np.any(frames[-1].get_momenta()))
        self.assertEqual(glob.glob(self.path("events", "event_*.traj")),
                         [self.path("events", "event_10.traj")])
        self.assertEqual(lean_steps(self.path("lean.traj"))[-1], 100)


STUB_FILES = {
    "torch/__init__.py": """
        class cuda:
            @staticmethod
            def is_available():
                return False
        def zeros(*args, **kwargs):
            raise RuntimeError("no CUDA in this stub")
        """,
    "fairchem/__init__.py": "",
    "fairchem/core/__init__.py": """
        from ase.calculators.lj import LennardJones
        class FAIRChemCalculator(LennardJones):
            def __init__(self, predictor, task_name=None):
                super().__init__(sigma=3.405, epsilon=0.0103, rc=8.5, smooth=True)
                print(f"[stub] FAIRChemCalculator(task_name={task_name})")
        """,
    "fairchem/core/units/__init__.py": "",
    "fairchem/core/units/mlip_unit/__init__.py": """
        class Settings:
            def __init__(self, name):
                self.name, self.nitro = name, name in ("default", "nitro")
        class Predictor:
            def __init__(self, settings):
                self.inference_settings = settings
        def load_predict_unit(path, inference_settings="default", device=None, **kw):
            print(f"[stub] load_predict_unit(device={device}, "
                  f"inference_settings={inference_settings})")
            return Predictor(Settings(inference_settings))
        """,
    "fairchem/core/units/mlip_unit/api/__init__.py": "",
    "fairchem/core/units/mlip_unit/api/inference.py": """
        def describe_inference_settings(settings):
            return "stub-" + settings.name
        """,
}


class UmaPolicyTests(RunTest):
    """The UMA template's device policy and settings report, with stub torch and
    fairchem modules (no GPU, no model)."""

    def setUp(self):
        super().setUp()
        self.stubs = self.path("stubs")
        for rel, text in STUB_FILES.items():
            path = os.path.join(self.stubs, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write(textwrap.dedent(text))

    def uma(self, *extra):
        args = ["-c", "model.pt", "-s", "ar.xyz", "-n", "10", "--thermostat",
                "csvr", "--charge", "0", "--multiplicity", "1", *extra]
        proc = generate(args, self.tmp)
        check(self, proc, "generation")
        return run_script("run.py", self.tmp, extra_paths=[self.stubs])

    def test_cuda_refused_without_gpu(self):
        proc = self.uma("--device", "cuda")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Refusing to run on the CPU", proc.stderr + proc.stdout)
        self.assertNotIn("[stub] load_predict_unit", proc.stdout)

    def test_auto_warns_and_reports_settings(self):
        proc = self.uma()
        check(self, proc, "run")
        self.assertIn("WARNING: DEVICE='auto' found no usable GPU", proc.stdout)
        self.assertIn("[stub] load_predict_unit(device=cpu, inference_settings=default)",
                      proc.stdout)
        self.assertIn("[uma] inference settings requested: FairChem default; "
                      "in use: stub-default (nitro=True); device: cpu", proc.stdout)

    def test_named_settings_passed(self):
        proc = self.uma("--device", "cpu", "--inference-settings", "traineval")
        check(self, proc, "run")
        self.assertNotIn("WARNING: DEVICE='auto'", proc.stdout)
        self.assertIn("inference_settings=traineval)", proc.stdout)
        self.assertIn("in use: stub-traineval (nitro=False)", proc.stdout)


METAD_INPUT = """\
UNITS LENGTH=A TIME=fs ENERGY=eV
d: DISTANCE ATOMS=1,2
mtd: METAD ARG=d PACE=20 HEIGHT=0.005 SIGMA=0.1 BIASFACTOR=5 FILE=HILLS FMT=%20.12f
PRINT ARG=d,mtd.bias STRIDE=1 FILE=COLVAR FMT=%20.12f
"""

OPES_INPUT = """\
UNITS LENGTH=A TIME=fs ENERGY=eV
d: DISTANCE ATOMS=1,2
opes: OPES_METAD_EXPLORE ...
  ARG=d PACE=20 BARRIER=0.05 SIGMA=0.1 FILE=KERNELS FMT=%20.12f
  STATE_WFILE=STATE STATE_RFILE=STATE STATE_WSTRIDE=200
...
PRINT ARG=d,opes.bias STRIDE=1 FILE=COLVAR FMT=%20.12f
"""


class BiasRestartTests(RunTest):
    """A biased run of 2 x 200 steps with a restart against 400 steps in one go:
    step counters, number and times of hills or kernels, the bias at the joint.

    What a restart reproduces. PLUMED deposits a hill or kernel at the joint
    step (step 200) at the end of the first run. The restart reads it back and
    recomputes step 200 with a bias that already contains it, whereas the run
    in one go computed step 200 before depositing it. So the duplicated COLVAR
    row of the joint shows a higher bias on the restart, in both methods:
    - METAD: the new hill is centred on the CV of that step, where its
      gradient is zero, so the forces and the trajectory are unchanged; the
      bias rises by exactly the hill's height (checked), and the runs agree
      after the joint (1e-6 here; measured about 1e-11).
    - OPES: the new kernel changes the normalised probability estimate, so
      the bias gradient and the first force after the restart change. The
      restart is consistent (same kernel count, kernel times and state time)
      but not exact: on this test the CV differs by about 6e-6 A one step
      after the joint, at most 3e-4 A over the next 200 steps, and the
      kernels' logweight by up to 3e-3; the tolerances below are about ten
      times these values. For sampling this is negligible.
    Everything up to and including the joint step is compared exactly."""

    def colvar(self, path):
        from cli.runtime.plumed_tools import read_plumed_table
        fields, rows = read_plumed_table(path)
        return fields, np.array(rows, dtype=float)

    def run_pair(self, plumed_text, bias_file, bias_col, first, cv, bias,
                 kernels, bck_allowed=()):
        """Run both and compare. first: atol of the CV one step after the
        joint; cv, bias, kernels: atol after the joint for the CV and the
        positions (A), the bias (eV) and the non-time columns of the hills or
        kernels deposited after the joint. bck_allowed: PLUMED's own backup
        files that may remain (OPES keeps bck.last.<state file>)."""
        self.write("plumed.dat", plumed_text)
        one, two = self.two_dirs("plumed.dat")
        args = BASE + ["--thermostat", "csvr", "--restart-interval", "200",
                       "-p", "plumed.dat"]
        self.gen_run(args + ["-n", "400"], one)
        self.gen_run(args + ["-n", "200"], two, output="chunk1.py")
        shutil.copy(os.path.join(two, "restart.traj"),
                    os.path.join(two, "restart_step200.traj"))
        out = self.gen_run(as_restart(args, "restart.traj") + ["-n", "200"],
                           two, output="chunk2.py")
        self.assertIn("PLUMED: restart=True, first step 200, log plumed_from200.log",
                      out.stdout)
        self.assertTrue(os.path.exists(os.path.join(two, "plumed.log")))
        for d in (one, two):     # no backup made by the tool; PLUMED's own only
            names = {os.path.basename(f) for f in glob.glob(os.path.join(d, "bck.*"))}
            self.assertLessEqual(names, set(bck_allowed), d)

        # hills / kernels: deposits at steps 20, 40, ..., 400 (t = 40 ... 800 fs)
        from cli.runtime.plumed_tools import read_plumed_table
        fields, rows_one = read_plumed_table(os.path.join(one, bias_file))
        _, rows_two = read_plumed_table(os.path.join(two, bias_file))
        self.assertEqual((len(rows_one), len(rows_two)), (20, 20))
        k1, k2 = np.array(rows_one, float), np.array(rows_two, float)
        self.assertEqual(k2[:, 0].tolist(), [40.0 * k for k in range(1, 21)])
        np.testing.assert_array_equal(k2[:, 0], k1[:, 0])
        np.testing.assert_allclose(k2[:10], k1[:10], rtol=0, atol=1e-10)   # up to the joint
        np.testing.assert_allclose(k2[10:, 1:], k1[10:, 1:], rtol=0, atol=kernels)

        # COLVAR: identical up to the joint; the joint row (t = 400 fs) appears
        # twice in the chunked run, with the same CV and the bias before and
        # after the deposition of that step (see the class docstring).
        cfields, c1 = self.colvar(os.path.join(one, "COLVAR"))
        _, c2 = self.colvar(os.path.join(two, "COLVAR"))
        self.assertEqual((len(c1), len(c2)), (401, 402))
        joint = np.where(np.isclose(c2[:, 0], 400.0))[0]
        self.assertEqual(joint.tolist(), [200, 201])
        np.testing.assert_allclose(c2[:201], c1[:201], rtol=0, atol=1e-10)
        self.assertAlmostEqual(c2[201, 1], c2[200, 1], places=10)
        after = c2[202:]
        ib = cfields.index(bias_col)
        np.testing.assert_array_equal(after[:, 0], c1[201:, 0])
        self.assertLess(abs(after[0, 1] - c1[201, 1]), first)
        np.testing.assert_allclose(after[:, 1], c1[201:, 1], rtol=0, atol=cv)
        np.testing.assert_allclose(after[:, ib], c1[201:, ib], rtol=0, atol=bias)

        a = read_frames(os.path.join(one, "restart.traj"))[-1]
        b = read_frames(os.path.join(two, "restart.traj"))[-1]
        self.assertEqual((a.info["step"], b.info["step"]), (400, 400))
        np.testing.assert_allclose(b.positions, a.positions, rtol=0, atol=cv)

        # a restart from the frame at step 200 now finds bias data after it
        sizes = {f: os.path.getsize(os.path.join(two, f)) for f in os.listdir(two)}
        proc = generate(as_restart(args, "restart_step200.traj") + ["-n", "200"],
                        two, output="stale.py")
        check(self, proc, "generation")
        proc = run_script("stale.py", two)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Biased restart aborted", proc.stderr + proc.stdout)
        for name, size in sizes.items():
            self.assertEqual(os.path.getsize(os.path.join(two, name)), size, name)
        return out, fields, k2, c2[200, ib], c2[201, ib]

    @skip_unless(plumed_status)
    def test_metad_restart(self):
        out, fields, hills, bias_before, bias_after = self.run_pair(
            METAD_INPUT, "HILLS", "mtd.bias",
            first=1e-6, cv=1e-6, bias=1e-6, kernels=1e-6)
        self.assertIn("mtd: HILLS holds 10 hills", out.stdout)
        # The bias at the joint rises by the hill of step 200 at its centre:
        # HILLS stores the well-tempered height times biasf / (biasf - 1).
        h, f = hills[9, fields.index("height")], hills[9, fields.index("biasf")]
        self.assertAlmostEqual(bias_after - bias_before, h * (f - 1) / f, places=9)

    @skip_unless(opes_status)
    def test_opes_restart(self):
        out, _, _, _, _ = self.run_pair(
            OPES_INPUT, "KERNELS", "opes.bias",
            first=1e-4, cv=3e-3, bias=3e-4, kernels=3e-2,
            bck_allowed=("bck.last.STATE",))
        self.assertIn("state file STATE written at t=400", out.stdout)

    def test_edited_input_refused(self):
        self.write("plumed.dat", METAD_INPUT)
        proc = generate(BASE + ["-n", "10", "-p", "plumed.dat"], self.tmp)
        check(self, proc, "generation")
        with open(self.path("plumed.dat"), "a") as fh:
            fh.write("# edited after generation\n")
        proc = run_script("run.py", self.tmp)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Regenerate the script", proc.stderr + proc.stdout)
