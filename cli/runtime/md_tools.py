# --- MD helpers: atom groups, writers, event monitor (embedded) --------------
# The generator imports these to parse atom lists and event definitions; a
# generated MD script carries a copy of them. Atom indices are 0-based (ASE).
import collections
import json
import os

import numpy as np

RESTART_KEY = "acli_restart"     # marks a restart frame written by this tool


# --------------------------------------------------------------------------- #
# atom index lists
# --------------------------------------------------------------------------- #
def parse_index_ranges(spec, natoms=None):
    """Parse '0-19,25 30-32' (0-based, ranges inclusive, ',' or blanks between
    items, '#' comments per line) into a sorted list of unique indices."""
    indices = set()
    for raw_line in str(spec).splitlines() or [""]:
        line = raw_line.split("#", 1)[0]
        for item in line.replace(",", " ").split():
            try:
                if "-" in item[1:]:
                    first, last = item.split("-", 1)
                    first, last = int(first), int(last)
                    if last < first:
                        raise ValueError
                    indices.update(range(first, last + 1))
                else:
                    indices.add(int(item))
            except ValueError:
                raise ValueError(f"bad atom index or range {item!r} (0-based "
                                 "integers, ranges as 'first-last')") from None
    result = sorted(indices)
    if result and result[0] < 0:
        raise ValueError(f"negative atom index {result[0]}")
    if natoms is not None and result and result[-1] >= natoms:
        raise ValueError(f"atom index {result[-1]} out of range for "
                         f"{natoms} atoms (indices are 0-based)")
    return result


def format_index_ranges(indices):
    """Compact form of a sorted index list: [0, 1, 2, 5] -> '0-2,5'."""
    parts, run = [], []
    for index in sorted(set(indices)):
        if run and index == run[-1] + 1:
            run.append(index)
            continue
        if run:
            parts.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [index]
    if run:
        parts.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(parts)


# --------------------------------------------------------------------------- #
# event definitions
# --------------------------------------------------------------------------- #
def parse_events_text(text):
    """Parse event definitions, one per line ('#' starts a comment):

        name  d   i j      <|>  threshold  n_checks
        name  dd  i j k l  <|>  threshold  n_checks

    'd' is the distance i-j, 'dd' the difference d(i,j) - d(k,l), in Angstrom,
    indices 0-based. An event fires when the value is beyond the threshold at
    n_checks consecutive checks."""
    events, names = [], set()
    for lineno, raw in enumerate(text.splitlines(), 1):
        words = raw.split("#", 1)[0].split()
        if not words:
            continue
        where = f"events line {lineno}"
        if len(words) < 3:
            raise ValueError(f"{where}: too few fields")
        name, kind = words[0], words[1].lower()
        natom = {"d": 2, "dd": 4}.get(kind)
        if natom is None:
            raise ValueError(f"{where}: kind must be 'd' or 'dd' (got {kind!r})")
        if len(words) != 2 + natom + 3:
            raise ValueError(f"{where}: '{kind}' needs {natom} atom indices, an "
                             "operator, a threshold and a number of checks")
        try:
            atoms = [int(w) for w in words[2:2 + natom]]
            op = words[2 + natom]
            threshold = float(words[3 + natom])
            nchecks = int(words[4 + natom])
        except ValueError:
            raise ValueError(f"{where}: indices and the number of checks must "
                             "be integers, the threshold a number") from None
        if op not in ("<", ">"):
            raise ValueError(f"{where}: operator must be '<' or '>' (got {op!r})")
        if nchecks < 1 or min(atoms) < 0:
            raise ValueError(f"{where}: the number of checks must be >= 1 and "
                             "indices >= 0")
        if name in names:
            raise ValueError(f"{where}: duplicate event name {name!r}")
        names.add(name)
        events.append({"name": name, "kind": kind, "atoms": atoms, "op": op,
                       "threshold": threshold, "nchecks": nchecks})
    if not events:
        raise ValueError("the events file defines no event")
    return events


# --------------------------------------------------------------------------- #
# file names (never rename or overwrite an earlier run's output)
# --------------------------------------------------------------------------- #
def first_free_name(path):
    """path if it does not exist, else '<root>_2<ext>', '<root>_3<ext>', ..."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{root}_{i}{ext}"):
        i += 1
    return f"{root}_{i}{ext}"


def per_run_name(path, start_step):
    """Output name for a run restarted at start_step: '<root>_from<step><ext>'
    (or the first free variant), so no earlier file is renamed or overwritten."""
    if not path:
        return path
    root, ext = os.path.splitext(path)
    return first_free_name(f"{root}_from{start_step}{ext}")


# --------------------------------------------------------------------------- #
# random numbers
# --------------------------------------------------------------------------- #
def thermostat_rng(seed, state_json=None, start_step=0):
    """The generator of the thermostat noise. Fresh run: seeded from
    [seed, 1] (a stream apart from the initial velocities). Restart from a
    frame that carries the generator state: that state, so the noise continues
    exactly. Restart without it: seeded from [seed, 1, start_step]."""
    if state_json:
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(state_json)
        return rng, "continued from the restart frame"
    if start_step:
        return (np.random.default_rng([seed, 1, start_step]),
                f"new stream from seed {seed} and step {start_step} (the "
                "restart frame holds no generator state)")
    return np.random.default_rng([seed, 1]), f"seed {seed}"


def rng_state_json(rng):
    return json.dumps(rng.bit_generator.state) if rng is not None else None


# --------------------------------------------------------------------------- #
# release of a group: fresh thermal momenta
# --------------------------------------------------------------------------- #
def thermalize_group(atoms, indices, temperature_K, rng):
    """Draw Maxwell-Boltzmann momenta at temperature_K for the atoms in indices
    and remove the group's net momentum (the rest keeps its momenta, so the
    total momentum is unchanged by the release). Returns the group temperature
    (3n - 3 degrees of freedom)."""
    from ase import units
    idx = np.asarray(indices, dtype=int)
    masses = atoms.get_masses()[idx]
    kT = units.kB * temperature_K
    p_new = rng.standard_normal((len(idx), 3)) * np.sqrt(masses * kT)[:, None]
    p_new -= masses[:, None] * p_new.sum(axis=0) / masses.sum()
    momenta = atoms.get_momenta()
    momenta[idx] = p_new
    atoms.set_momenta(momenta, apply_constraint=True)
    dof = 3 * len(idx) - 3
    if dof <= 0:
        return float("nan")
    ekin = 0.5 * float((p_new ** 2 / masses[:, None]).sum())
    return 2.0 * ekin / (dof * units.kB)


# --------------------------------------------------------------------------- #
# writers
# --------------------------------------------------------------------------- #
def _bare_frame(atoms, step, with_momenta=False, info=None):
    """A copy with numbers, positions, cell and pbc only (and momenta and
    masses on request); info holds the step."""
    from ase import Atoms
    frame = Atoms(numbers=atoms.get_atomic_numbers(),
                  positions=atoms.get_positions(), cell=atoms.get_cell(),
                  pbc=atoms.get_pbc())
    if with_momenta:
        if atoms.has("masses"):
            frame.set_masses(atoms.get_masses())
        frame.set_momenta(atoms.get_momenta(), apply_constraint=False)
    frame.info = {"step": int(step)}
    if info:
        frame.info.update(info)
    return frame


def last_step_in(path):
    """The 'step' of the last frame of a trajectory, or None."""
    from ase.io.trajectory import Trajectory
    try:
        with Trajectory(path) as traj:
            if len(traj) == 0:
                return None
            return int(traj[-1].info.get("step"))
    except Exception:
        return None


class LeanWriter:
    """Positions, cell and step only (no momenta, forces or energies).

    Fresh run: the file is new (an old one is backed up by the caller). Restart
    from a frame at step S: appended when the file's last frame is at S, else a
    new file '<root>_from<S><ext>'; frames at or before the last one written
    are skipped, so the joint is not duplicated."""

    def __init__(self, path, atoms, dyn, restarting, start_step):
        from ase.io.trajectory import Trajectory
        mode = "w"
        if restarting and os.path.exists(path):
            last = last_step_in(path)
            if last == start_step:
                mode = "a"
                print(f"[lean] appending to {path} (last frame at step "
                      f"{last})", flush=True)
            else:
                new = per_run_name(path, start_step)
                print(f"[lean] {path} ends at step {last}, not at the restart "
                      f"step {start_step}: writing {new}", flush=True)
                path = new
        self.path = path
        self.atoms, self.dyn = atoms, dyn
        self.last = start_step if mode == "a" else None
        self.traj = Trajectory(path, mode)

    def __call__(self):
        step = self.dyn.nsteps
        if self.last is not None and step <= self.last:
            return
        self.traj.write(_bare_frame(self.atoms, step))
        self.last = step

    def close(self):
        self.traj.close()


class RestartWriter:
    """One restart frame (positions, momenta, cell, step, time, seed and the
    thermostat generator state), replaced atomically: written to a temporary
    file, then renamed over the old frame."""

    def __init__(self, path, atoms, dyn, timestep_fs, seed, rng=None):
        self.path = path
        self.atoms, self.dyn = atoms, dyn
        self.timestep_fs, self.seed, self.rng = timestep_fs, seed, rng
        self.last = None

    def __call__(self):
        from ase.io.trajectory import Trajectory
        step = self.dyn.nsteps
        if step == self.last:
            return
        info = {RESTART_KEY: 1, "time_fs": step * self.timestep_fs,
                "seed": int(self.seed)}
        state = rng_state_json(self.rng)
        if state is not None:
            info["rng_state"] = state
        frame = _bare_frame(self.atoms, step, with_momenta=True, info=info)
        tmp = f"{self.path}.tmp"
        with Trajectory(tmp, "w") as traj:
            traj.write(frame)
        os.replace(tmp, self.path)
        self.last = step


# --------------------------------------------------------------------------- #
# event monitor
# --------------------------------------------------------------------------- #
class EventMonitor:
    """Watch distances (or differences of distances) every `stride` steps.

    A ring buffer keeps positions and momenta every `stride` steps over the
    last `window` steps. When an event's value is beyond its threshold at
    `nchecks` consecutive checks, the buffer is written to
    <outdir>/event_<step>.traj and a line to <outdir>/events.log; the run goes
    on. The event is re-armed after `nchecks` consecutive checks on the other
    side."""

    def __init__(self, events, atoms, dyn, stride, window, timestep_fs,
                 outdir="events"):
        natoms = len(atoms)
        for event in events:
            if max(event["atoms"]) >= natoms:
                raise SystemExit(f"event {event['name']}: atom index "
                                 f"{max(event['atoms'])} out of range for "
                                 f"{natoms} atoms (0-based)")
        self.events = [dict(event, count=0, fired=False) for event in events]
        self.atoms, self.dyn = atoms, dyn
        self.timestep_fs = timestep_fs
        self.outdir = outdir
        self.mic = bool(np.any(atoms.pbc))
        self.buffer = collections.deque(maxlen=max(window // stride, 0) + 1)
        self.fired_files = []

    def value(self, event):
        i = event["atoms"]
        d1 = self.atoms.get_distance(i[0], i[1], mic=self.mic)
        if event["kind"] == "d":
            return d1
        return d1 - self.atoms.get_distance(i[2], i[3], mic=self.mic)

    def __call__(self):
        step = self.dyn.nsteps
        self.buffer.append((step, self.atoms.get_positions().copy(),
                            self.atoms.get_momenta().copy()))
        fired, rearmed = [], []
        for event in self.events:
            val = self.value(event)
            beyond = (val < event["threshold"] if event["op"] == "<"
                      else val > event["threshold"])
            if not event["fired"]:
                event["count"] = event["count"] + 1 if beyond else 0
                if event["count"] >= event["nchecks"]:
                    event["fired"], event["count"] = True, 0
                    fired.append((event, val))
            else:
                event["count"] = event["count"] + 1 if not beyond else 0
                if event["count"] >= event["nchecks"]:
                    event["fired"], event["count"] = False, 0
                    rearmed.append((event, val))
        if fired or rearmed:
            os.makedirs(self.outdir, exist_ok=True)
        path = None
        if fired:
            path = self._dump(step)
        with_log = fired or rearmed
        if with_log:
            log = os.path.join(self.outdir, "events.log")
            new = not os.path.exists(log)
            with open(log, "a") as handle:
                if new:
                    handle.write("# step time_fs event value threshold op "
                                 "action file\n")
                for event, val in fired:
                    handle.write(f"{step} {step * self.timestep_fs:.2f} "
                                 f"{event['name']} {val:.4f} "
                                 f"{event['threshold']} {event['op']} fired "
                                 f"{os.path.basename(path)}\n")
                    print(f"[event] {event['name']} fired at step {step} "
                          f"(value {val:.4f}); {len(self.buffer)} frames -> "
                          f"{path}", flush=True)
                for event, val in rearmed:
                    handle.write(f"{step} {step * self.timestep_fs:.2f} "
                                 f"{event['name']} {val:.4f} "
                                 f"{event['threshold']} {event['op']} rearmed "
                                 "-\n")

    def _dump(self, step):
        from ase.io.trajectory import Trajectory
        path = first_free_name(os.path.join(self.outdir, f"event_{step}.traj"))
        with Trajectory(path, "w") as traj:
            for frame_step, positions, momenta in self.buffer:
                frame = _bare_frame(self.atoms, frame_step)
                frame.set_positions(positions)
                if self.atoms.has("masses"):
                    frame.set_masses(self.atoms.get_masses())
                frame.set_momenta(momenta, apply_constraint=False)
                traj.write(frame)
        self.fired_files.append(path)
        return path
