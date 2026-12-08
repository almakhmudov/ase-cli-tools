"""Unit tests of the run-time helpers and of script generation (no MD runs)."""

import os
import py_compile
import unittest

from cli import generate
from cli.config import JobConfig
from cli.runtime import md_tools, plumed_tools
from cli.runtime.plumed_tools import PlumedInputError

from .helpers import TempDirTest, opes_probe, plumed_status, skip_unless


class PlumedInputTests(unittest.TestCase):
    def test_one_action_per_line(self):
        text = """
        # a comment line
        UNITS LENGTH=A TIME=fs   # trailing comment
        d: DISTANCE ATOMS=1,2
        mtd: METAD ...
           ARG=d PACE=20   # inside a block
           HEIGHT=0.1 SIGMA=0.1
        ... METAD
        g: GROUP ATOMS={1 2 3}
        PRINT ARG=d FILE=COLVAR
        ENDPLUMED
        this is not read
        """
        actions = plumed_tools.plumed_actions_from_text(text)
        self.assertEqual(actions, [
            "UNITS LENGTH=A TIME=fs",
            "d: DISTANCE ATOMS=1,2",
            "mtd: METAD ARG=d PACE=20 HEIGHT=0.1 SIGMA=0.1",
            "g: GROUP ATOMS={1 2 3}",
            "PRINT ARG=d FILE=COLVAR",
        ])
        label, name, kw, flags = plumed_tools.parse_action(actions[3])
        self.assertEqual((label, name, kw["ATOMS"]), ("g", "GROUP", "{1 2 3}"))

    def test_refused_inputs(self):
        for text in ("INCLUDE FILE=other.dat",
                     "RESTART",
                     "d: DISTANCE ATOMS=1,2\nMETAD ARG=d PACE=1 RESTART=YES",
                     "m: METAD ...\n ARG=d PACE=1\n",
                     "...\n"):
            with self.assertRaises(PlumedInputError, msg=text):
                plumed_tools.plumed_actions_from_text(text)

    def test_int_expression_and_time_units(self):
        self.assertEqual(plumed_tools.int_expression("500*100"), 50000)
        self.assertEqual(plumed_tools.int_expression("2000"), 2000)
        with self.assertRaises(PlumedInputError):
            plumed_tools.int_expression("2e3")
        self.assertEqual(plumed_tools.time_unit_ps(["d: DISTANCE ATOMS=1,2"]), 1.0)
        self.assertEqual(plumed_tools.time_unit_ps(["UNITS TIME=fs"]), 1.0e-3)
        self.assertEqual(plumed_tools.time_unit_ps(["UNITS TIME=0.5"]), 0.5)
        with self.assertRaises(PlumedInputError):
            plumed_tools.time_unit_ps(["UNITS NATURAL"])


OPES = ("o: OPES_METAD_EXPLORE ARG=d PACE=20 BARRIER=1 SIGMA=0.1 "
        "STATE_WFILE=STATE STATE_RFILE=STATE STATE_WSTRIDE=200")


class BiasSetupTests(unittest.TestCase):
    def errors(self, actions, nsteps=400, interval=200):
        return plumed_tools.validate_bias_setup(actions, nsteps, interval)

    def test_opes_needs_state_keywords(self):
        errs, _ = self.errors(["d: DISTANCE ATOMS=1,2",
                               "o: OPES_METAD_EXPLORE ARG=d PACE=20 BARRIER=1"])
        self.assertTrue(any("STATE_WFILE" in e for e in errs), errs)

    def test_opes_cadence(self):
        self.assertEqual(self.errors([OPES])[0], [])
        errs, _ = self.errors([OPES], interval=100)
        self.assertTrue(any("STATE_WSTRIDE=200" in e for e in errs), errs)
        errs, _ = self.errors([OPES], nsteps=300)
        self.assertTrue(any("multiple of the restart interval" in e for e in errs), errs)
        errs, _ = self.errors([OPES.replace("STATE_RFILE=STATE", "STATE_RFILE=X")])
        self.assertTrue(any("STATE_RFILE" in e for e in errs), errs)
        errs, _ = self.errors([OPES + " STORE_STATES"])
        self.assertTrue(any("STORE_STATES" in e for e in errs), errs)
        errs, warns = self.errors([OPES], interval=None)
        self.assertEqual(errs, [])
        self.assertTrue(any("no restart frames" in w for w in warns), warns)

    def test_metad_needs_pace(self):
        errs, _ = self.errors(["METAD ARG=d HEIGHT=1 SIGMA=0.1"])
        self.assertTrue(any("PACE" in e for e in errs), errs)


class BiasRestartCheckTests(TempDirTest):
    """check_bias_restart on synthetic PLUMED-format files."""

    def hills(self, times, name="HILLS"):
        lines = ["#! FIELDS time d sigma_d height biasf",
                 "#! SET multivariate false"]
        lines += [f"{t:.6f} 1.0 0.1 0.01 5.0" for t in times]
        self.write(name, "\n".join(lines) + "\n")

    def state(self, time, nker=3, name="STATE"):
        lines = ["#! FIELDS time d sigma_d height",
                 "#! SET action OPES_METAD_EXPLORE_state",
                 "#! SET counter 4"]
        lines += [f"{time:.6f} 1.0 0.1 0.5"] * nker
        self.write(name, "\n".join(lines) + "\n")

    def levels(self, actions, step, dt=2.0):
        return [(lvl, msg) for lvl, msg in plumed_tools.check_bias_restart(
            actions, step, dt, workdir=self.tmp)]

    def test_metad(self):
        actions = ["UNITS TIME=fs", "d: DISTANCE ATOMS=1,2",
                   "m: METAD ARG=d PACE=20 HEIGHT=0.1 SIGMA=0.1"]
        self.hills([40.0 * k for k in range(1, 11)])          # steps 20..200
        self.assertEqual([lvl for lvl, _ in self.levels(actions, 200)], ["info"])
        msgs = self.levels(actions, 100)                       # hills after it
        self.assertEqual(msgs[0][0], "error")
        self.assertIn("after the restart time", msgs[0][1])
        msgs = self.levels(actions, 240)                       # one hill short
        self.assertEqual([lvl for lvl, _ in msgs], ["warning", "info"])
        os.remove(self.path("HILLS"))
        self.assertEqual(self.levels(actions, 200)[0][0], "error")

    def test_metad_time_in_ps(self):
        actions = ["d: DISTANCE ATOMS=1,2",
                   "m: METAD ARG=d PACE=20 HEIGHT=0.1 SIGMA=0.1"]
        self.hills([0.04 * k for k in range(1, 11)])           # ps
        self.assertEqual([lvl for lvl, _ in self.levels(actions, 200)], ["info"])

    def test_opes(self):
        actions = ["UNITS TIME=fs", "d: DISTANCE ATOMS=1,2", OPES]
        self.state(400.0)
        self.write("KERNELS", "#! FIELDS time d sigma_d height logweight\n"
                   + "".join(f"{40.0 * k:.6f} 1 0.1 0.5 0\n" for k in range(1, 11)))
        self.assertEqual([lvl for lvl, _ in self.levels(actions, 200)], ["info"])
        msgs = self.levels(actions, 100)
        self.assertEqual(msgs[0][0], "error")
        self.assertIn("was written at", msgs[0][1])
        self.write("KERNELS", "#! FIELDS time d sigma_d height logweight\n"
                   + "".join(f"{40.0 * k:.6f} 1 0.1 0.5 0\n" for k in range(1, 13)))
        self.assertEqual([lvl for lvl, _ in self.levels(actions, 200)],
                         ["info", "warning"])
        os.remove(self.path("STATE"))
        self.assertEqual(self.levels(actions, 200)[0][0], "error")

    def test_unreadable_file_is_an_error(self):
        actions = ["UNITS TIME=fs", "m: METAD ARG=d PACE=20 HEIGHT=0.1 SIGMA=0.1"]
        self.write("HILLS", "#! FIELDS time d sigma_d height biasf\n"
                   "40.0000000000001.0000000000000.100000000000\n")
        msgs = self.levels(actions, 200)
        self.assertEqual(msgs[0][0], "error")
        self.assertIn("give FMT a width", msgs[0][1])

    def test_unknown_step(self):
        msgs = plumed_tools.check_bias_restart(["UNITS TIME=fs"], None, 1.0)
        self.assertEqual(msgs[0][0], "warning")


class MdToolsTests(TempDirTest):
    def test_index_ranges(self):
        self.assertEqual(md_tools.parse_index_ranges("0-3, 7 9-10"),
                         [0, 1, 2, 3, 7, 9, 10])
        self.assertEqual(md_tools.parse_index_ranges("# c\n5\n1-2 # x\n"), [1, 2, 5])
        self.assertEqual(md_tools.format_index_ranges([0, 1, 2, 5, 7, 8]), "0-2,5,7-8")
        for bad in ("a", "3-1", "-2", "1.5"):
            with self.assertRaises(ValueError, msg=bad):
                md_tools.parse_index_ranges(bad)
        with self.assertRaises(ValueError):
            md_tools.parse_index_ranges("0-10", natoms=5)

    def test_events_text(self):
        events = md_tools.parse_events_text(
            "# comment\nbond d 0 1 < 1.2 3\npt dd 0 1 1 2 > 0.0 2  # x\n")
        self.assertEqual(events[0], {"name": "bond", "kind": "d", "atoms": [0, 1],
                                     "op": "<", "threshold": 1.2, "nchecks": 3})
        self.assertEqual(events[1]["atoms"], [0, 1, 1, 2])
        for bad in ("a x 0 1 < 1 1", "a d 0 < 1 1", "a d 0 1 = 1 1",
                    "a d 0 1 < 1 0", "a d 0 1 < 1 1\na d 0 1 < 1 1", ""):
            with self.assertRaises(ValueError, msg=bad):
                md_tools.parse_events_text(bad)

    def test_names(self):
        target = self.path("log.txt")
        self.assertEqual(md_tools.first_free_name(target), target)
        self.write("log.txt", "x")
        self.assertEqual(md_tools.first_free_name(target), self.path("log_2.txt"))
        self.assertEqual(md_tools.per_run_name(target, 200),
                         self.path("log_from200.txt"))

    def test_thermostat_rng_roundtrip(self):
        rng, _ = md_tools.thermostat_rng(7)
        rng.standard_normal(5)
        state = md_tools.rng_state_json(rng)
        again, note = md_tools.thermostat_rng(7, state, 100)
        self.assertEqual(rng.standard_normal(3).tolist(),
                         again.standard_normal(3).tolist())
        self.assertIn("continued", note)

    def test_event_monitor_rearms(self):
        import numpy as np
        from ase import Atoms

        class Dyn:
            nsteps = 0
        atoms = Atoms("Ar2", positions=[[0, 0, 0], [3, 0, 0]])
        atoms.set_momenta(np.zeros((2, 3)))
        dyn = Dyn()
        events = md_tools.parse_events_text("close d 0 1 < 2.0 2\n")
        mon = md_tools.EventMonitor(events, atoms, dyn, stride=1, window=3,
                                    timestep_fs=1.0, outdir=self.path("ev"))
        for step, x in enumerate([3, 1.5, 1.5, 1.5, 3, 3, 1.5, 1.5]):
            dyn.nsteps = step
            atoms.positions[1, 0] = x
            mon()
        self.assertEqual([os.path.basename(p) for p in mon.fired_files],
                         ["event_2.traj", "event_7.traj"])
        from ase.io import read
        frames = read(mon.fired_files[0], index=":")
        self.assertEqual([f.info["step"] for f in frames], [0, 1, 2])
        with open(self.path("ev", "events.log")) as fh:
            actions = [line.split()[6] for line in fh if not line.startswith("#")]
        self.assertEqual(actions, ["fired", "rearmed", "fired"])


class GenerateTests(TempDirTest):
    def cfg(self, **kw):
        base = dict(calculator="lj", structure="in.xyz", cell="10 10 10",
                    nsteps=400)
        base.update(kw)
        return JobConfig(**base)

    def compile(self, text):
        path = self.write("gen.py", text)
        py_compile.compile(path, doraise=True)

    def test_plumed_embedded_with_md5(self):
        src = self.write("plumed.dat", "UNITS TIME=fs\nd: DISTANCE ATOMS=1,2\n"
                         "m: METAD ...\n ARG=d PACE=20\n HEIGHT=0.1 SIGMA=0.1\n...\n")
        text = generate.generate_md_script(self.cfg(plumed=src))
        self.compile(text)
        self.assertIn(f"PLUMED_MD5 = '{plumed_tools.file_md5(src)}'", text)
        self.assertIn("    'm: METAD ARG=d PACE=20 HEIGHT=0.1 SIGMA=0.1',", text)

    def test_plumed_opes_refused_without_state(self):
        src = self.write("plumed.dat", "d: DISTANCE ATOMS=1,2\n"
                         "OPES_METAD_EXPLORE ARG=d PACE=20 BARRIER=1\n")
        with self.assertRaises(generate.GenerationError):
            generate.generate_md_script(self.cfg(plumed=src))

    def test_uma_settings_and_device(self):
        text = generate.generate_md_script(JobConfig(
            checkpoint="model.pt", structure="in.xyz", device="cuda",
            inference_settings="traineval"))
        self.compile(text)
        self.assertRegex(text, r"INFERENCE_SETTINGS\s+= 'traineval'")
        self.assertRegex(text, r"DEVICE\s+= 'cuda'")
        self.assertIn("Refusing to run on the CPU", text)
        text = generate.generate_md_script(JobConfig(checkpoint="model.pt",
                                                     structure="in.xyz"))
        self.assertRegex(text, r"INFERENCE_SETTINGS\s+= None")

    def test_other_calculators_unchanged(self):
        text = generate.generate_md_script(JobConfig(
            calculator="mace", variant="mace_off", checkpoint="m.model",
            structure="in.xyz"))
        self.compile(text)
        self.assertNotIn("INFERENCE_SETTINGS", text)
        self.assertNotIn("_cuda_usable", text)

    def test_groups_and_events_embedded(self):
        idx = self.write("frozen.txt", "# solute\n0-3\n8\n")
        ev = self.write("events.txt", "far d 0 1 > 0.5 3\n")
        text = generate.generate_md_script(self.cfg(
            freeze_file=idx, thermalize="10-11", events=ev))
        self.compile(text)
        self.assertRegex(text, r"FREEZE\s+= '0-3,8'")
        self.assertRegex(text, r"THERMALIZE\s+= '10-11'")
        self.assertIn("'name': 'far'", text)
        with self.assertRaises(generate.GenerationError):
            generate.generate_md_script(self.cfg(freeze="0-3", thermalize="3"))
        with self.assertRaises(generate.GenerationError):
            generate.generate_md_script(self.cfg(freeze="0", freeze_file=idx))

    def test_traj_off_needs_log_interval(self):
        with self.assertRaises(generate.GenerationError):
            generate.generate_md_script(self.cfg(traj_interval=0))
        with self.assertRaises(generate.GenerationError):
            generate.generate_md_script(self.cfg(traj_interval=0, wrap=True,
                                                 log_interval=10))
        text = generate.generate_md_script(self.cfg(traj_interval=0,
                                                    log_interval=10))
        self.compile(text)

    def test_every_template_compiles(self):
        for calc, extra in (("uma", dict(checkpoint="m.pt")), ("lj", {}),
                            ("orca", {}), ("grace", {})):
            for job, thermo in (("nvt", "csvr"), ("nvt", "langevin"),
                                ("nvt", "nose_hoover"), ("nve", None)):
                cfg = JobConfig(calculator=calc, structure="in.xyz", job=job,
                                thermostat=thermo, lean_traj="lean.traj",
                                restart_frame="restart.traj", **extra)
                self.compile(generate.generate_md_script(cfg))
        for calc in ("uma", "lj"):
            cfg = JobConfig(calculator=calc, checkpoint="m.pt",
                            structure="in.xyz", job="singlepoint")
            self.compile(generate.generate_singlepoint_script(cfg))
            cfg.job = "relax"
            self.compile(generate.generate_relax_script(cfg))



class PlumedProbeTests(unittest.TestCase):
    """The OPES probe may refuse its line only because the action is unknown
    (no opes module); any other refusal is a bug of the probe line, which
    would otherwise skip the OPES tests on a PLUMED that has the module."""

    @skip_unless(plumed_status)
    def test_opes_probe_refused_only_as_unknown_action(self):
        kind, msg = opes_probe()
        self.assertIn(kind, ("ok", "unknown"),
                      f"the OPES probe line was refused for another reason:\n{msg}")


if __name__ == "__main__":
    unittest.main()
