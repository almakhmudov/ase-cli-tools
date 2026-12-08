# --- PLUMED input and restart helpers (embedded from ase-cli-tools) ----------
# The generator imports these functions to read a PLUMED input file into one
# action per line and to check the bias settings; a generated script carries a
# copy of them to check a biased restart before PLUMED starts.
import hashlib
import os


class PlumedInputError(ValueError):
    """A PLUMED input that the tool refuses to embed or restart."""


def file_md5(path):
    """MD5 hex digest of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_words(line):
    """Split a PLUMED line into words, keeping {...} groups (which may contain
    spaces) as one word."""
    words, current, depth = [], [], 0
    for char in line:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        if char.isspace() and depth == 0:
            if current:
                words.append("".join(current))
                current = []
        else:
            current.append(char)
    if depth != 0:
        raise PlumedInputError(f"unbalanced braces in PLUMED line: {line!r}")
    if current:
        words.append("".join(current))
    return words


def parse_action(line):
    """Return (label, ACTION, {KEY: value}, [FLAGS]) for one PLUMED action line.

    Keywords and flags are upper-cased; values keep their case."""
    words = _split_words(line)
    if not words:
        raise PlumedInputError("empty PLUMED action")
    label = None
    if words[0].endswith(":"):
        label = words[0][:-1]
        words = words[1:]
        if not words:
            raise PlumedInputError(f"label without an action: {line!r}")
    name = words[0].upper()
    keywords, flags = {}, []
    for word in words[1:]:
        if "=" in word:
            key, value = word.split("=", 1)
            keywords[key.upper()] = value
        else:
            flags.append(word.upper())
    if "LABEL" in keywords:
        label = keywords["LABEL"]
    return label, name, keywords, flags


def plumed_actions_from_text(text):
    """Turn the text of a PLUMED input into a list with one action per line.

    Comments (from '#') and blank lines are dropped; a continuation block (an
    action line ending in '...', closed by a line starting with '...') is joined
    into one line; reading stops at ENDPLUMED. Refused, because the embedded copy
    would not be what runs or the tool controls it: INCLUDE, a RESTART action and
    a RESTART= keyword (the tool sets PLUMED's restart flag itself)."""
    joined, block = [], None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        words = _split_words(line)
        if block is not None:
            if words[0] == "...":
                joined.append(" ".join(block[1]))
                block = None
            else:
                block[1].extend(words)
            continue
        if words[-1] == "...":
            block = (lineno, words[:-1])
            continue
        if words[0] == "...":
            raise PlumedInputError(f"line {lineno}: '...' closes no open block")
        joined.append(" ".join(words))
    if block is not None:
        raise PlumedInputError(f"the continuation block opened on line {block[0]} "
                               "is not closed by a line starting with '...'")
    actions = []
    for action in joined:
        _, name, keywords, flags = parse_action(action)
        if name == "ENDPLUMED":
            break
        if name == "INCLUDE":
            raise PlumedInputError("INCLUDE is not supported: put the included "
                                   "lines in the input file itself, so the "
                                   "embedded copy is the whole input")
        if name == "RESTART":
            raise PlumedInputError("remove the RESTART action: the generated "
                                   "script sets PLUMED's restart flag itself "
                                   "(on for a restart, off for a fresh run)")
        if "RESTART" in keywords:
            raise PlumedInputError(f"remove RESTART= from the {name} line: the "
                                   "generated script sets PLUMED's restart flag")
        actions.append(action)
    return actions


def int_expression(value, what="value"):
    """Integer from a PLUMED number such as '2000' or '500*100'."""
    try:
        result = 1
        for factor in str(value).split("*"):
            result *= int(factor)
        return result
    except ValueError:
        raise PlumedInputError(f"{what} must be an integer or a product of "
                               f"integers (got {value!r})") from None


_TIME_UNITS_PS = {"ps": 1.0, "fs": 1.0e-3, "ns": 1.0e3,
                  "atomic": 2.418884326585747e-5}


def time_unit_ps(actions):
    """PLUMED's time unit in ps, from the UNITS action (default ps)."""
    for action in actions:
        _, name, keywords, flags = parse_action(action)
        if name != "UNITS":
            continue
        if "NATURAL" in flags:
            raise PlumedInputError("UNITS NATURAL is not supported by the "
                                   "restart check; give TIME in ps, fs or ns")
        value = keywords.get("TIME")
        if value is None:
            return 1.0
        if value.lower() in _TIME_UNITS_PS:
            return _TIME_UNITS_PS[value.lower()]
        try:
            return float(value)
        except ValueError:
            raise PlumedInputError(f"unknown UNITS TIME={value!r}") from None
    return 1.0


_OPES_RESTARTABLE = ("OPES_METAD", "OPES_METAD_EXPLORE")


def bias_actions(actions):
    """The history-dependent biases whose restart this tool checks.

    Returns (biases, unchecked): biases is a list of dicts (kind METAD or OPES
    with their files, PACE and state settings); unchecked names other actions
    that keep a history (other OPES and metadynamics variants)."""
    biases, unchecked = [], []
    for action in actions:
        label, name, keywords, flags = parse_action(action)
        if name == "METAD":
            biases.append({
                "kind": "METAD", "action": name, "label": label,
                "file": keywords.get("FILE", "HILLS"),
                "pace": (int_expression(keywords["PACE"], "PACE")
                         if "PACE" in keywords else None),
                "walkers": "WALKERS_N" in keywords or "WALKERS_MPI" in flags,
            })
        elif name in _OPES_RESTARTABLE:
            stride = keywords.get("STATE_WSTRIDE")
            biases.append({
                "kind": "OPES", "action": name, "label": label,
                "file": keywords.get("FILE", "KERNELS"),
                "pace": (int_expression(keywords["PACE"], "PACE")
                         if "PACE" in keywords else None),
                "state_wfile": keywords.get("STATE_WFILE"),
                "state_rfile": keywords.get("STATE_RFILE"),
                "state_wstride": (int_expression(stride, "STATE_WSTRIDE")
                                  if stride is not None else None),
                "store_states": "STORE_STATES" in flags,
                "walkers": "WALKERS_MPI" in flags,
            })
        elif name.startswith("OPES_") or name in ("PBMETAD", "MAZE_MEMETIC_SAMPLING"):
            unchecked.append(name)
    return biases, unchecked


def validate_bias_setup(actions, nsteps, restart_interval=None):
    """Check the bias settings against the run cadence when a script is made.

    Returns (errors, warnings). An OPES bias must write its state at the same
    interval as the restart frames and read it back from the same file
    (STATE_WFILE, STATE_RFILE, STATE_WSTRIDE); PLUMED ignores STATE_RFILE on a
    fresh run, so one input serves every chunk of a run."""
    errors, warnings = [], []
    try:
        biases, unchecked = bias_actions(actions)
        time_unit_ps(actions)
    except PlumedInputError as exc:
        return [str(exc)], []
    for name in unchecked:
        warnings.append(f"the restart of {name} is not checked by this tool")
    for bias in biases:
        tag = bias["label"] or bias["action"]
        if bias["pace"] is None:
            errors.append(f"{tag}: PACE is required")
        if bias["walkers"]:
            warnings.append(f"{tag}: multiple walkers are not covered by the "
                            "restart check")
        if bias["kind"] != "OPES":
            continue
        missing = [key for key in ("STATE_WFILE", "STATE_RFILE", "STATE_WSTRIDE")
                   if bias[key.lower()] is None]
        if missing:
            errors.append(
                f"{tag}: add {', '.join(missing)} for an exact restart (e.g. "
                "STATE_WFILE=STATE STATE_RFILE=STATE STATE_WSTRIDE=<restart "
                "interval>); PLUMED ignores STATE_RFILE on a fresh run")
            continue
        if bias["state_rfile"] != bias["state_wfile"]:
            errors.append(f"{tag}: STATE_RFILE ({bias['state_rfile']}) must be "
                          f"the STATE_WFILE ({bias['state_wfile']}) so each "
                          "chunk reads the state the previous one wrote")
        if bias["store_states"]:
            errors.append(f"{tag}: STORE_STATES appends every state to one "
                          "file; leave it out so the file holds the last state")
        if restart_interval is None:
            warnings.append(f"{tag}: no restart frames are written "
                            "(--restart-frame); an exact restart needs a frame "
                            "at the step of the last state")
        else:
            if bias["state_wstride"] != restart_interval:
                errors.append(f"{tag}: STATE_WSTRIDE={bias['state_wstride']} "
                              f"must equal the restart interval "
                              f"({restart_interval}) so the state and the "
                              "restart frame are written at the same steps")
            if nsteps % restart_interval:
                errors.append(f"{tag}: the number of steps ({nsteps}) must be "
                              f"a multiple of the restart interval "
                              f"({restart_interval}) so the last state matches "
                              "the last restart frame")
    return errors, warnings


def read_plumed_table(path):
    """Read a PLUMED output file: (field names of the first '#! FIELDS' line,
    rows of words). Comment and SET lines are skipped."""
    fields, rows = None, []
    with open(path) as handle:
        for line in handle:
            if line.startswith("#!"):
                parts = line.split()
                if fields is None and len(parts) > 2 and parts[1] == "FIELDS":
                    fields = parts[2:]
                continue
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line.split())
    return fields, rows


def _column(path, name):
    fields, rows = read_plumed_table(path)
    if not fields or name not in fields:
        raise PlumedInputError(f"{path}: no '{name}' column in its FIELDS line")
    index = fields.index(name)
    try:
        return [float(row[index]) for row in rows]
    except (ValueError, IndexError):
        raise PlumedInputError(f"{path}: cannot read the '{name}' column as "
                               "numbers (columns run together? give FMT a "
                               "width, e.g. FMT=%20.12f)") from None


def check_bias_restart(actions, restart_step, timestep_fs, workdir="."):
    """Check the bias files before a biased restart from MD step restart_step.

    Returns a list of (level, message), level 'error', 'warning' or 'info'.
    METAD: the hills file must exist and hold no hill after the restart time
    (it is the bias itself); its number of hills is compared with
    restart_step // PACE (PLUMED deposits at PACE, 2 PACE, ...; never at the
    first step of a run). OPES: the state file (STATE_RFILE) must exist and must
    have been written at the restart time; kernels after that time in the
    kernels file (an output only) are reported."""
    messages = []
    if restart_step is None:
        return [("warning", "the step of the restart frame is unknown, so the "
                 "bias files cannot be checked against it")]
    unit_ps = time_unit_ps(actions)
    t_restart = restart_step * timestep_fs * 1.0e-3 / unit_ps
    tol = 0.5 * timestep_fs * 1.0e-3 / unit_ps
    biases, _ = bias_actions(actions)
    for bias in biases:
        try:
            messages += _check_one_bias(bias, restart_step, t_restart, tol,
                                        workdir)
        except PlumedInputError as exc:
            messages.append(("error", str(exc)))
    return messages


def _check_one_bias(bias, restart_step, t_restart, tol, workdir):
    """The restart messages of one METAD or OPES action."""
    messages = []
    tag = bias["label"] or bias["action"]
    if bias["kind"] == "METAD":
        path = os.path.join(workdir, bias["file"])
        if not os.path.isfile(path):
            messages.append(("error", f"{tag}: hills file {bias['file']} "
                             "not found; a METAD restart reads it"))
            return messages
        times = _column(path, "time")
        late = [t for t in times if t > t_restart + tol]
        if late:
            messages.append((
                "error", f"{tag}: {bias['file']} holds {len(late)} hill(s) "
                f"after the restart time {t_restart:g} (last at "
                f"{max(late):g}); the bias would include them. Restart "
                "from a frame at or after the last hill, or start from a "
                "copy of the file cut at the restart time"))
            return messages
        if bias["pace"]:
            expected = restart_step // bias["pace"]
            if len(times) != expected:
                messages.append((
                    "warning", f"{tag}: {bias['file']} holds {len(times)} "
                    f"hills; {expected} expected from step {restart_step} "
                    f"and PACE={bias['pace']}"))
        last = f", last at {max(times):g}" if times else ""
        messages.append(("info", f"{tag}: {bias['file']} holds {len(times)} "
                         f"hills{last}; restart time {t_restart:g}"))
    else:
        state = bias["state_rfile"]
        if state is None:
            messages.append(("error", f"{tag}: no STATE_RFILE; an exact "
                             "OPES restart reads the state file"))
            return messages
        path = os.path.join(workdir, state)
        if not os.path.isfile(path):
            messages.append(("error", f"{tag}: state file {state} not "
                             "found; an OPES restart reads it"))
            return messages
        times = _column(path, "time")
        if not times:
            messages.append(("error", f"{tag}: state file {state} holds "
                             "no kernel"))
            return messages
        if max(abs(t - t_restart) for t in times) > tol:
            messages.append((
                "error", f"{tag}: state file {state} was written at "
                f"t={times[0]:g}, the restart frame is at t={t_restart:g}; "
                "restart from the frame written with that state"))
            return messages
        messages.append(("info", f"{tag}: state file {state} written at "
                         f"t={times[0]:g} with {len(times)} compressed "
                         "kernel(s); restart time matches"))
        kernels = os.path.join(workdir, bias["file"])
        if os.path.isfile(kernels):
            ktimes = _column(kernels, "time")
            late = [t for t in ktimes if t > t_restart + tol]
            if late:
                messages.append((
                    "warning", f"{tag}: {bias['file']} lists {len(late)} "
                    "kernel(s) after the restart time (from an interrupted "
                    "run); they are not in the state that is read, but the "
                    "file will hold both segments"))
        else:
            messages.append(("warning", f"{tag}: kernels file "
                             f"{bias['file']} not found"))
    return messages
