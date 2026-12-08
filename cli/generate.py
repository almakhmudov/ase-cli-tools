"""Assemble standalone, runnable ASE scripts from skeleton templates.

The generator is deliberately dumb: it stitches together skeleton files
(``templates/``) chosen via the component ``registry`` and bakes the parameter
values into a single block. All domain code lives in the templates, so adding a
calculator or job is a matter of a new template + a registry entry -- the ASE
way of composing swappable pieces.
"""

from __future__ import annotations

import os
import stat
import subprocess
import textwrap
from datetime import date
from string import Template
from typing import Dict, List, Optional, Tuple

from . import __version__, registry
from .config import NVTConfig, WrapConfig
from .runtime import md_tools, plumed_tools

_PKG = os.path.dirname(os.path.abspath(__file__))
_TDIR = os.path.join(_PKG, "templates")


class GenerationError(ValueError):
    """The requested job cannot be generated (bad option or input file)."""


# --------------------------------------------------------------------------- #
# template loading + small parsing helpers
# --------------------------------------------------------------------------- #
def _load(rel: str) -> str:
    with open(os.path.join(_TDIR, rel)) as fh:
        return fh.read()


_TRUE = {"true", "t", "1", "yes", "y", "on"}


def _parse_pbc(value: str):
    vals = [tok.lower() in _TRUE for tok in value.replace(",", " ").split()]
    return vals[0] if len(vals) == 1 else vals


def _parse_cell(value: Optional[str]):
    if not value:
        return None
    nums = [float(x) for x in value.replace(",", " ").split()]
    # 3 (a b c) and 6 (a b c al be ga) are accepted by Cell.new directly; a flat
    # 9-value list is not, so fold it into a 3x3 (row-major) for atoms.set_cell.
    if len(nums) == 9:
        return [nums[0:3], nums[3:6], nums[6:9]]
    return nums


def _parse_vec(value: Optional[str]):
    """Parse a vector like '0 0 0' into a list of floats (or None if blank)."""
    if not value:
        return None
    return [float(x) for x in value.replace(",", " ").split()]


def _read_plumed(path: str) -> Tuple[List[str], str]:
    """Read a PLUMED input file into one action per line (comments dropped,
    '...' continuation blocks joined) and return it with the file's md5."""
    try:
        with open(path) as fh:
            text = fh.read()
    except OSError as exc:
        raise GenerationError(f"cannot read the PLUMED input {path!r}: {exc}")
    try:
        actions = plumed_tools.plumed_actions_from_text(text)
    except plumed_tools.PlumedInputError as exc:
        raise GenerationError(f"PLUMED input {path}: {exc}")
    if not actions:
        raise GenerationError(f"PLUMED input {path} holds no action")
    return actions, plumed_tools.file_md5(path)


def _runtime_source(module) -> str:
    """The source text of a run-time helper module, to embed in a script."""
    with open(module.__file__) as fh:
        return fh.read().rstrip("\n") + "\n"


def _tool_commit() -> str:
    """', commit <hash>[-dirty]' when the package runs from a git checkout of
    ase-cli-tools, else '' (no git, an installed copy, any error)."""
    try:
        top = subprocess.run(["git", "-C", _PKG, "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=10)
        if (top.returncode != 0 or os.path.realpath(top.stdout.strip())
                != os.path.realpath(os.path.dirname(_PKG))):
            return ""
        head = subprocess.run(["git", "-C", _PKG, "rev-parse", "--short=12",
                               "HEAD"], capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            return ""
        dirty = subprocess.run(["git", "-C", _PKG, "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        flag = "-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else ""
        return f", commit {head.stdout.strip()}{flag}"
    except (OSError, subprocess.SubprocessError):
        return ""


def _index_spec(spec: Optional[str], path: Optional[str], flag: str) -> Optional[List[int]]:
    """Atom indices from an option value or a file (0-based), or None."""
    if spec and path:
        raise GenerationError(f"give {flag} or {flag}-file, not both")
    if path:
        try:
            with open(path) as fh:
                spec = fh.read()
        except OSError as exc:
            raise GenerationError(f"cannot read {flag}-file {path!r}: {exc}")
    if not spec:
        return None
    try:
        indices = md_tools.parse_index_ranges(spec)
    except ValueError as exc:
        raise GenerationError(f"{flag}: {exc}")
    if not indices:
        raise GenerationError(f"{flag}: no atom index given")
    return indices


def md_features(cfg: NVTConfig):
    """Validate the MD-only options and resolve them.

    Returns (resolved, warnings): resolved holds the frozen and released index
    lists, the parsed events, the PLUMED actions and md5 and the log interval.
    Raises GenerationError on an option that cannot work."""
    warnings: List[str] = []
    errors: List[str] = []
    resolved: Dict[str, object] = {}

    if cfg.traj_interval < 0:
        errors.append("--traj-interval must be >= 0 (0 switches the full "
                      "trajectory off)")
    if cfg.traj_interval == 0 and cfg.wrap:
        errors.append("--wrap needs the full trajectory (--traj-interval > 0)")
    log_interval = cfg.log_interval if cfg.log_interval is not None else cfg.traj_interval
    if log_interval <= 0:
        errors.append("the log needs an interval > 0: set --log-interval when "
                      "--traj-interval is 0")
    resolved["log_interval"] = log_interval

    for name, value in (("--lean-interval", cfg.lean_interval),
                        ("--restart-interval", cfg.restart_interval),
                        ("--event-stride", cfg.event_stride)):
        if value <= 0:
            errors.append(f"{name} must be > 0")
    if cfg.event_window < 0:
        errors.append("--event-window must be >= 0")
    if errors:
        raise GenerationError("; ".join(errors))

    if cfg.lean_traj and cfg.restart_frame and cfg.restart_interval % cfg.lean_interval:
        warnings.append(f"the restart interval ({cfg.restart_interval}) is not a "
                        f"multiple of the lean interval ({cfg.lean_interval}): "
                        "a restarted run starts a new lean file instead of "
                        "appending")
    if cfg.lean_traj and cfg.nsteps % cfg.lean_interval:
        warnings.append(f"--nsteps ({cfg.nsteps}) is not a multiple of the lean "
                        f"interval ({cfg.lean_interval}): the next chunk starts "
                        "a new lean file instead of appending")

    frozen = _index_spec(cfg.freeze, cfg.freeze_file, "--freeze")
    released = _index_spec(cfg.thermalize, cfg.thermalize_file, "--thermalize")
    if frozen and released and set(frozen) & set(released):
        both = sorted(set(frozen) & set(released))
        raise GenerationError("atoms both frozen and thermalized: "
                              + md_tools.format_index_ranges(both))
    resolved["frozen"], resolved["released"] = frozen, released

    events = None
    if cfg.events:
        try:
            with open(cfg.events) as fh:
                events = md_tools.parse_events_text(fh.read())
        except OSError as exc:
            raise GenerationError(f"cannot read --events {cfg.events!r}: {exc}")
        except ValueError as exc:
            raise GenerationError(f"--events {cfg.events}: {exc}")
        if cfg.event_window < cfg.event_stride:
            warnings.append("--event-window is shorter than --event-stride: an "
                            "event file holds one frame")
    resolved["events"] = events

    resolved["plumed"] = None
    if cfg.plumed is not None:
        actions, md5 = _read_plumed(cfg.plumed)
        errs, warns = plumed_tools.validate_bias_setup(
            actions, cfg.nsteps,
            cfg.restart_interval if cfg.restart_frame else None)
        if errs:
            raise GenerationError(f"PLUMED input {cfg.plumed}: " + "; ".join(errs))
        warnings += [f"PLUMED input {cfg.plumed}: {w}" for w in warns]
        resolved["plumed"] = (actions, md5)
    return resolved, warnings


def _traj_paths(cfg: NVTConfig):
    ext = "traj" if cfg.traj_format == "traj" else "xyz"
    stem = os.path.splitext(cfg.traj)[0]
    return f"{stem}.{ext}", f"{stem}_wrapped.{ext}", cfg.traj_format


def _orca_blocks(cfg: NVTConfig) -> str:
    """Assemble ORCA's ``orcablocks`` string: a leading ``%pal nprocs N end``
    when parallelism was requested, then the user's own ``% ... end`` text.
    Several blocks are just newline-separated -- ASE takes one string."""
    blocks = []
    if cfg.nprocs:
        blocks.append(f"%pal nprocs {cfg.nprocs} end")
    if cfg.orcablocks:
        blocks.append(cfg.orcablocks)
    return "\n".join(blocks)


def _orca_simpleinput(orcasimpleinput: str, needs_forces: bool) -> str:
    """ORCA only writes a gradient when the '!' line asks for one, and ASE reads
    forces from that gradient file. Append ``EnGrad`` when forces are needed (any
    MD step; a single point with forces on) and the user has not already
    requested a gradient, so forces 'just work' rather than coming back empty."""
    if not needs_forces or "engrad" in orcasimpleinput.lower():
        return orcasimpleinput
    return f"{orcasimpleinput} EnGrad".strip()


def parse_pseudopotentials(pairs: Optional[List[str]]) -> Optional[Dict[str, str]]:
    """Turn ``['Na=na.UPF', 'Cl=cl.UPF']`` into ``{'Na': 'na.UPF', ...}``.

    Front-end helper (shared by the flags and the wizard); raises ValueError on a
    malformed entry so the caller can report it."""
    if not pairs:
        return None
    out: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"pseudopotential {item!r} must be 'Element=file.UPF'")
        element, filename = item.split("=", 1)
        out[element.strip()] = filename.strip()
    return out


def _infer_scalar(value: str):
    """Best-effort type inference for a pw.x keyword value: int, float, bool
    (true/false/.true./.false.) or, failing those, the string as-is."""
    text = value.strip()
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    low = text.lower()
    if low in ("true", ".true."):
        return True
    if low in ("false", ".false."):
        return False
    return text


def parse_input_data(pairs: Optional[List[str]]) -> Optional[Dict[str, object]]:
    """Turn ``['ecutwfc=60', 'disk_io=low']`` into a flat pw.x ``input_data``
    dict with inferred value types. Raises ValueError on a malformed entry."""
    if not pairs:
        return None
    out: Dict[str, object] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"input entry {item!r} must be 'key=value'")
        key, value = item.split("=", 1)
        out[key.strip()] = _infer_scalar(value)
    return out


def _qe_kpts(value: Optional[str]):
    """Parse a k-point grid '4 4 4' into a tuple, or None for Gamma-point only."""
    if not value:
        return None
    return tuple(int(x) for x in value.replace(",", " ").split())


def _qe_input_data(cfg: NVTConfig, needs_forces: bool) -> Dict[str, object]:
    """Assemble the flat pw.x ``input_data`` dict: the cutoffs, then the user's
    extra keywords, then the force/stress flags when the job needs them (ASE does
    not add these itself, so without them QE prints no forces)."""
    data: Dict[str, object] = {}
    if cfg.ecutwfc is not None:
        data["ecutwfc"] = cfg.ecutwfc
    if cfg.ecutrho is not None:
        data["ecutrho"] = cfg.ecutrho
    if cfg.input_data:
        data.update(cfg.input_data)          # user entries win over the cutoffs
    if needs_forces:
        data.setdefault("tprnfor", True)
        data.setdefault("tstress", True)
    return data


def _apply_force_keywords(values: Dict[str, str], cfg: NVTConfig,
                          needs_forces: bool) -> None:
    """Patch the QM code's force-request keyword into the rendered `values`.

    ASE does not add these automatically: ORCA needs ``EnGrad`` on its "!" line,
    Quantum ESPRESSO needs ``tprnfor``/``tstress`` in ``input_data``. Only done
    when the job actually needs forces (all MD/relax; single-point when on)."""
    if cfg.calculator == "orca":
        values["ORCASIMPLEINPUT"] = repr(
            _orca_simpleinput(cfg.orcasimpleinput, needs_forces))
    elif cfg.calculator == "espresso":
        values["INPUT_DATA"] = repr(_qe_input_data(cfg, needs_forces))


def _charge_spin_block(uses_cs: bool) -> str:
    """The atoms.info charge/spin lines spliced into calculators that read them
    from ``atoms.info`` via the ``$CHARGE_SPIN`` placeholder (UMA). Calculators
    that take charge/spin as constructor args (ORCA) omit the placeholder, so the
    block is silently dropped by ``safe_substitute``."""
    if not uses_cs:
        return ""
    return ("\n# This calculator uses the system's total charge and spin "
            "multiplicity.\n"
            'atoms.info["charge"] = CHARGE\n'
            'atoms.info["spin"] = MULTIPLICITY\n')


# --------------------------------------------------------------------------- #
# parameter rendering
# --------------------------------------------------------------------------- #
def _param_values(cfg: NVTConfig, traj_path: str, wrapped_path: str) -> Dict[str, str]:
    """Map every possible parameter NAME to its Python-literal text."""
    return {
        "STRUCTURE": repr(cfg.structure),
        "RESTART": repr(cfg.restart),
        "DEVICE": repr(cfg.device),
        "CELL": repr(_parse_cell(cfg.cell)),
        "PBC": repr(_parse_pbc(cfg.pbc)),
        "CHARGE": str(cfg.charge),
        "MULTIPLICITY": str(cfg.multiplicity),
        "CHECKPOINT": repr(cfg.checkpoint),
        # TASK_NAME (UMA) and MODEL (GRACE) are supplied by the chosen variant's
        # fixed "values"; PRECISION is resolved from the variant default.
        "PRECISION": repr(cfg.precision),
        "DISPERSION": str(cfg.dispersion),
        "EXTERNAL_FIELD": repr(_parse_vec(cfg.external_field)),
        "COMMAND": repr(cfg.command),
        "ORCASIMPLEINPUT": repr(cfg.orcasimpleinput),
        "ORCABLOCKS": repr(_orca_blocks(cfg)),
        "PSEUDOPOTENTIALS": repr(cfg.pseudopotentials or {}),
        "PSEUDO_DIR": repr(cfg.pseudo_dir),
        "INPUT_DATA": repr(_qe_input_data(cfg, needs_forces=False)),
        "KPTS": repr(_qe_kpts(cfg.kpts)),
        "SP_FORCES": str(cfg.sp_forces),
        "SP_OUTPUT": repr(cfg.sp_output),
        "TEMPERATURE": str(cfg.temperature),
        "TIMESTEP": str(cfg.timestep),
        "NSTEPS": str(cfg.nsteps),
        "TRAJ_INTERVAL": str(cfg.traj_interval),
        "TDAMP": repr(cfg.tdamp),
        "TCHAIN": str(cfg.tchain),
        "TLOOP": str(cfg.tloop),
        "FRICTION": repr(cfg.friction),
        "TAUT": repr(cfg.taut),
        "SEED": str(cfg.seed),
        "FMAX": str(cfg.fmax),
        "TRAJ": repr(traj_path),
        "LOG": repr(cfg.log),
        "LAST_FRAME": repr(cfg.last_frame),
        "WRAPPED": repr(wrapped_path),
        "PLUMED_LOG": repr(cfg.plumed_log),
        "PREV_STEPS": repr(cfg.prev_steps),
        "INFERENCE_SETTINGS": repr(cfg.inference_settings),
        "LJ_SIGMA": repr(cfg.lj_sigma),
        "LJ_EPSILON": repr(cfg.lj_epsilon),
        "LJ_RC": repr(cfg.lj_rc),
        "LOG_INTERVAL": str(cfg.log_interval if cfg.log_interval is not None
                            else cfg.traj_interval),
        "LEAN_TRAJ": repr(cfg.lean_traj),
        "LEAN_INTERVAL": str(cfg.lean_interval),
        "RESTART_FRAME": repr(cfg.restart_frame),
        "RESTART_INTERVAL": str(cfg.restart_interval),
        "FREEZE": "None",
        "THERMALIZE": "None",
        "EVENTS": "None",
        "EVENT_STRIDE": str(cfg.event_stride),
        "EVENT_WINDOW": str(cfg.event_window),
    }


def _render_events(events) -> str:
    """An EVENTS list literal, one event per line."""
    if not events:
        return "None"
    lines = ["["]
    lines += [f"    {event!r}," for event in events]
    lines.append("]")
    return "\n".join(lines)


def _render_params(keys: List[str], values: Dict[str, str],
                   plumed: Optional[Tuple[List[str], str, str]] = None) -> str:
    """The parameter block; plumed = (actions, source path, md5) appends the
    embedded PLUMED input."""
    width = max((len(k) for k in keys), default=0)
    lines = [f"{k:<{width}} = {values[k]}" for k in keys]
    if plumed is not None:
        actions, source, md5 = plumed
        lines.append("")
        lines.append("# PLUMED input embedded for reproducibility (one action "
                     "per line), read from")
        lines.append("# PLUMED_SOURCE when the script was generated; the run "
                     "stops if that file is")
        lines.append("# present and its md5 differs from PLUMED_MD5.")
        lines.append(f"PLUMED_SOURCE = {source!r}")
        lines.append(f"PLUMED_MD5 = {md5!r}")
        lines.append("PLUMED_INPUT = [")
        lines += [f"    {line!r}," for line in actions]
        lines.append("]")
    return "\n".join(lines)


def _header(title: str, script_name: str) -> str:
    return Template(_load("header.py.tmpl")).substitute(
        TITLE=title, VERSION=__version__, COMMIT=_tool_commit(),
        DATE=date.today(), SCRIPT_NAME=script_name)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def generate_md_script(cfg: NVTConfig, script_name: str = "run_md.py") -> str:
    """Assemble an MD script from the registry components named in `cfg`.

    Which calculator and job skeleton are used is looked up by name, so this
    function does not need to change when new components are registered.
    """
    if cfg.calculator not in registry.CALCULATORS:
        raise KeyError(f"unknown calculator {cfg.calculator!r}; "
                       f"available: {sorted(registry.CALCULATORS)}")
    if cfg.job not in registry.JOBS:
        raise KeyError(f"unknown job {cfg.job!r}; "
                       f"available: {sorted(registry.JOBS)}")

    calc = registry.CALCULATORS[cfg.calculator]
    job = registry.JOBS[cfg.job]
    biased = cfg.plumed is not None
    traj_path, wrapped_path, fmt = _traj_paths(cfg)
    values = _param_values(cfg, traj_path, wrapped_path)

    # MD-only options: validated here as well as in the front-end, so every
    # caller (flags, wizard, API) gets the same checks.
    features, _ = md_features(cfg)
    if features["frozen"]:
        values["FREEZE"] = repr(md_tools.format_index_ranges(features["frozen"]))
    if features["released"]:
        values["THERMALIZE"] = repr(md_tools.format_index_ranges(features["released"]))
    values["EVENTS"] = _render_events(features["events"])
    values["LOG_INTERVAL"] = str(features["log_interval"])

    # MD needs forces at every step; make the QM codes request them.
    _apply_force_keywords(values, cfg, needs_forces=True)

    # Resolve the chosen variant to its component skeleton (every calculator is a
    # variant family). An unknown variant raises KeyError here.
    variant_name, comp = registry.resolve_variant(cfg.calculator, cfg.variant)

    # A variant may pin fixed parameter values baked into the script (a UMA task
    # head, a GRACE model name, ...); these override the cfg-derived values.
    for name, value in comp.get("values", {}).items():
        values[name] = repr(value)

    # Precision: fall back to the variant's default when the config leaves it
    # unset (None). Maps to MACE's default_dtype / Orb's precision in templates.
    pspec = comp.get("precision")
    if pspec:
        values["PRECISION"] = repr(cfg.precision or pspec["default"])

    # Charge/spin. A variant that uses them may either bake the atoms.info lines
    # into its own skeleton (MACE-POLAR, Orb-v3-omol) or rely on the $CHARGE_SPIN
    # placeholder (UMA). We always compute the block and hand it to
    # safe_substitute; skeletons without the placeholder simply ignore it.
    uses_cs = bool(comp.get("uses_charge_spin"))
    charge_spin_block = _charge_spin_block(uses_cs)

    # Resolve the dynamics driver: a thermostat for a thermostatted job (NVT), or
    # a fixed integrator (NVE). The driver skeleton builds the ASE ``dyn`` object
    # and is spliced into the shared MD tail at its $DRIVER slot.
    thermo_name, thermo = registry.resolve_thermostat(cfg.job, cfg.thermostat)
    if thermo is not None:
        driver_template = thermo["template"]
        driver_params = thermo["params"]
    else:
        driver_template = job["driver_template"]
        driver_params = []

    # Collect the parameter names contributed by each selected component.
    keys = list(registry.SHARED_PARAMS)
    keys += comp["params"]
    if uses_cs and "CHARGE" not in comp["params"]:
        keys += ["CHARGE", "MULTIPLICITY"]
    keys += job["params"]
    keys += driver_params
    if cfg.wrap:
        keys += registry.FEATURES["wrap"]["params"]
    if biased:
        keys += registry.FEATURES["plumed"]["params"]

    plumed_block = None
    if biased:
        actions, md5 = features["plumed"]
        plumed_block = (actions, cfg.plumed, md5)
    params_block = _render_params(keys, values, plumed_block)

    job_label = job["label"]
    if thermo is not None:
        job_label += f" ({thermo['label']})"
    title = f"{job_label} with {comp.get('label', calc['label'])}"
    if biased:
        title += " + PLUMED"

    # Assemble: header + preamble + MD helpers + calculator + attach + job
    # (+ wrap feature). The run-time helper modules are embedded verbatim.
    attach = (Template(_load(registry.FEATURES["plumed"]["attach_template"]))
              .substitute(PLUMED_TOOLS=_runtime_source(plumed_tools).rstrip("\n"))
              if biased else _load("attach/plain.py.tmpl"))
    parts = [
        _header(title, script_name),
        Template(_load("preamble.py.tmpl")).substitute(PARAMS=params_block),
        "\n" + _runtime_source(md_tools),
        Template(_load(comp["template"])).safe_substitute(
            CHARGE_SPIN=charge_spin_block),
        attach,
    ]
    writer = _load("writers/traj.py.tmpl" if fmt == "traj" else "writers/xyz.py.tmpl")
    driver_text = _load(driver_template).strip("\n")
    parts.append(
        Template(_load(job["template"])).substitute(
            DRIVER=driver_text,
            TRAJ_WRITER=textwrap.indent(writer.rstrip("\n"), "    "))
    )
    if cfg.wrap:
        parts.append(_load(registry.FEATURES["wrap"]["append_template"]))

    return "".join(parts)


# Backwards-compatible alias.
generate_nvt_script = generate_md_script


def generate_singlepoint_script(cfg: NVTConfig,
                                script_name: str = "run_sp.py") -> str:
    """Assemble a single-point (energy/forces) script.

    Shares the header + preamble + calculator + attach with the MD path, but the
    job tail just evaluates the calculator and writes the results -- no
    velocities, thermostat or trajectory. Works with any calculator (the ORCA
    QM code is its natural pairing, but an MLIP single point is valid too)."""
    if cfg.calculator not in registry.CALCULATORS:
        raise KeyError(f"unknown calculator {cfg.calculator!r}; "
                       f"available: {sorted(registry.CALCULATORS)}")
    if cfg.job not in registry.JOBS:
        raise KeyError(f"unknown job {cfg.job!r}; "
                       f"available: {sorted(registry.JOBS)}")

    calc = registry.CALCULATORS[cfg.calculator]
    job = registry.JOBS[cfg.job]
    traj_path, wrapped_path, _ = _traj_paths(cfg)
    values = _param_values(cfg, traj_path, wrapped_path)

    # Request forces from the QM codes only when actually wanted, so an
    # energy-only single point stays cheap.
    _apply_force_keywords(values, cfg, needs_forces=cfg.sp_forces)

    variant_name, comp = registry.resolve_variant(cfg.calculator, cfg.variant)
    for name, value in comp.get("values", {}).items():
        values[name] = repr(value)
    pspec = comp.get("precision")
    if pspec:
        values["PRECISION"] = repr(cfg.precision or pspec["default"])

    uses_cs = bool(comp.get("uses_charge_spin"))
    charge_spin_block = _charge_spin_block(uses_cs)

    keys = list(registry.SHARED_PARAMS)
    keys += comp["params"]
    if uses_cs and "CHARGE" not in comp["params"]:
        keys += ["CHARGE", "MULTIPLICITY"]
    keys += job["params"]
    params_block = _render_params(keys, values, None)

    title = f"{job['label']} with {comp.get('label', calc['label'])}"

    parts = [
        _header(title, script_name),
        Template(_load("preamble.py.tmpl")).substitute(PARAMS=params_block),
        Template(_load(comp["template"])).safe_substitute(
            CHARGE_SPIN=charge_spin_block),
        _load("attach/plain.py.tmpl"),
        _load(job["template"]),
    ]
    return "".join(parts)


def generate_relax_script(cfg: NVTConfig,
                          script_name: str = "run_relax.py") -> str:
    """Assemble a geometry-optimization script.

    Like single-point it shares the header/preamble/calculator/attach, then
    splices the chosen ASE optimizer (BFGS/LBFGS/FIRE) into the relax tail and
    runs to the force threshold. Forces are needed every step, so ORCA is made
    to request a gradient."""
    if cfg.calculator not in registry.CALCULATORS:
        raise KeyError(f"unknown calculator {cfg.calculator!r}; "
                       f"available: {sorted(registry.CALCULATORS)}")
    if cfg.job not in registry.JOBS:
        raise KeyError(f"unknown job {cfg.job!r}; "
                       f"available: {sorted(registry.JOBS)}")

    calc = registry.CALCULATORS[cfg.calculator]
    job = registry.JOBS[cfg.job]
    traj_path, wrapped_path, _ = _traj_paths(cfg)
    values = _param_values(cfg, traj_path, wrapped_path)

    # A relaxation evaluates forces at every step; make the QM codes request them.
    _apply_force_keywords(values, cfg, needs_forces=True)

    variant_name, comp = registry.resolve_variant(cfg.calculator, cfg.variant)
    for name, value in comp.get("values", {}).items():
        values[name] = repr(value)
    pspec = comp.get("precision")
    if pspec:
        values["PRECISION"] = repr(cfg.precision or pspec["default"])

    uses_cs = bool(comp.get("uses_charge_spin"))
    charge_spin_block = _charge_spin_block(uses_cs)

    # Resolve the optimizer algorithm (the relax counterpart of a thermostat).
    opt_name, opt = registry.resolve_optimizer(cfg.job, cfg.optimizer)

    keys = list(registry.SHARED_PARAMS)
    keys += comp["params"]
    if uses_cs and "CHARGE" not in comp["params"]:
        keys += ["CHARGE", "MULTIPLICITY"]
    keys += job["params"]
    params_block = _render_params(keys, values, None)

    title = (f"{job['label']} ({opt['label']}) with "
             f"{comp.get('label', calc['label'])}")

    parts = [
        _header(title, script_name),
        Template(_load("preamble.py.tmpl")).substitute(PARAMS=params_block),
        Template(_load(comp["template"])).safe_substitute(
            CHARGE_SPIN=charge_spin_block),
        _load("attach/plain.py.tmpl"),
        Template(_load(job["template"])).substitute(OPTIMIZER=opt["class"]),
    ]
    return "".join(parts)


def generate_wrap_script(cfg: WrapConfig, script_name: str = "run_wrap.py") -> str:
    """Assemble a standalone trajectory-wrapping script."""
    output = cfg.output or (os.path.splitext(cfg.input)[0] + "_wrapped.extxyz")
    header = _header("Wrap trajectory frames into the cell", script_name)
    body = Template(_load(registry.POSTPROCESS["wrap"]["template"])).substitute(
        INPUT=repr(cfg.input), OUTPUT=repr(output))
    return header + "\n" + body


def write_script(text: str, path: str) -> str:
    """Write a generated script to `path` and make it executable."""
    with open(path, "w") as fh:
        fh.write(text)
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path
