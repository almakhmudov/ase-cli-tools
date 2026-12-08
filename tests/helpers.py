"""Shared helpers for the tests: generic Lennard-Jones argon boxes, script
generation and runs in temporary directories, PLUMED probes."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_argon_box(path, repeat=2, rattle=0.05, seed=1):
    """A periodic fcc argon box (4 * repeat**3 atoms), slightly rattled."""
    from ase.build import bulk
    from ase.io import write
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((repeat,) * 3)
    atoms.rattle(rattle, seed=seed)
    write(path, atoms)
    return atoms


def _env(extra_paths=()):
    env = dict(os.environ)
    paths = list(extra_paths) + [REPO]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def generate(args, cwd, output="run.py", job="md"):
    """Run `python -m cli.app <job> run <args> -o <output>` in cwd; returns the
    completed process (check its returncode)."""
    cmd = [sys.executable, "-m", "cli.app", job, "run", *args, "-o", output]
    return subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True,
                          text=True, timeout=120)


def run_script(script, cwd, extra_paths=()):
    """Run a generated script in cwd; returns the completed process."""
    return subprocess.run([sys.executable, script], cwd=cwd,
                          env=_env(extra_paths), capture_output=True,
                          text=True, timeout=600)


def check(test, proc, what):
    """Fail the test with the process output when it did not exit with 0."""
    if proc.returncode != 0:
        test.fail(f"{what} failed (exit {proc.returncode})\n--- stdout\n"
                  f"{proc.stdout[-4000:]}\n--- stderr\n{proc.stderr[-4000:]}")


def _probe(code):
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=60)
    return proc.returncode == 0, (proc.stderr.strip().splitlines() or [""])[-1]


_PLUMED_PROBE = """
    import os, plumed
    p = plumed.Plumed()
    p.cmd("setNatoms", 2)
    p.cmd("setMDEngine", "probe")
    p.cmd("setLogFile", os.devnull)
    p.cmd("setTimestep", 1.0)
    p.cmd("init")
    p.cmd("readInputLine", "d: DISTANCE ATOMS=1,2")
    p.cmd("readInputLine", "METAD ARG=d PACE=10 HEIGHT=0.1 SIGMA=0.1 FILE=%s")
""" % os.devnull

_OPES_PROBE = _PLUMED_PROBE + """
    p.cmd("readInputLine", "OPES_METAD_EXPLORE ARG=d PACE=10 BARRIER=1 SIGMA=0.1 FILE=%s")
""" % os.devnull

_cache = {}


def plumed_status():
    """(available, reason) for PLUMED's Python interface with METAD."""
    if "plumed" not in _cache:
        ok, why = _probe(_PLUMED_PROBE)
        _cache["plumed"] = (ok, "" if ok else f"PLUMED Python interface not "
                            f"usable here ({why})")
    return _cache["plumed"]


def opes_status():
    """(available, reason) for PLUMED with the opes module."""
    if "opes" not in _cache:
        ok, why = plumed_status()
        if not ok:
            _cache["opes"] = (False, why)
        else:
            ok, why = _probe(_OPES_PROBE)
            _cache["opes"] = (ok, "" if ok else "PLUMED has no opes module "
                              f"(OPES_METAD_EXPLORE refused: {why})")
    return _cache["opes"]


def skip_unless(status):
    """unittest skip decorator that prints the reason."""
    ok, why = status()
    if not ok:
        print(f"\n[skip] {why}", file=sys.stderr)
    return unittest.skipUnless(ok, why)


class TempDirTest(unittest.TestCase):
    """A test case with a fresh temporary directory in self.tmp."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="acli_test_")
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def write(self, name, text):
        with open(self.path(name), "w") as fh:
            fh.write(textwrap.dedent(text))
        return self.path(name)
