"""Typed job descriptions shared by every front-end (CLI, future GUI).

A config object fully describes a job, independent of how it was collected
(flags, interactive prompts, a GUI form, ...). Keeping this separate from the
Typer layer is what lets several front-ends drive the same run logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class JobConfig:
    """A job description. Which calculator and job skeleton are assembled is
    chosen by name from the registry, so this stays valid as new components are
    added (e.g. calculator='mace', job='npt', or job='singlepoint').

    It is a superset of the fields every job needs: an MD job reads the dynamics
    fields (temperature, timestep, thermostat, ...) and ignores ``sp_output``; a
    single-point job reads only the calculator + structure fields and ignores the
    dynamics ones. Fields a given job does not use simply are not rendered into
    its script (the registry lists each job's parameter names)."""

    checkpoint: Optional[str] = None     # calculator checkpoint (.pt); not all need one
    structure: Optional[str] = None      # starting structure / trajectory
    restart: Optional[str] = None        # restart trajectory (positions+velocities)

    # registry component selection. Every calculator is a variant family; the
    # variant selects the family member (MACE-MP, ...), the UMA task head (omol,
    # ...) or the GRACE model. None -> the calculator's default_variant.
    calculator: str = "uma"              # key in registry.CALCULATORS
    variant: Optional[str] = None        # variant key, e.g. "mace_mp" / "omol"
    job: str = "nvt"                     # key in registry.JOBS

    # Floating-point precision for MACE (default_dtype) and Orb (precision).
    # None -> use the calculator/variant default from the registry.
    precision: Optional[str] = None
    dispersion: bool = False         # MACE-MP only: D3 dispersion correction
    external_field: Optional[str] = None  # MACE-POLAR: "Ex Ey Ez" (optional)
    # "auto" picks CUDA when torch sees a GPU, else the CPU (UMA prints a
    # warning then); "cuda" makes UMA refuse to start without a usable GPU.
    device: str = "auto"
    # UMA only: FairChem inference settings by name (e.g. "default", "nitro",
    # "multigpu", "high-precision", "batch", "traineval" in fairchem-core
    # 2.26.0). None -> the argument is not passed, so FairChem's default runs.
    inference_settings: Optional[str] = None

    # Lennard-Jones test calculator (ASE; argon-like defaults, eV and Angstrom).
    lj_sigma: float = 3.405
    lj_epsilon: float = 0.0103
    lj_rc: float = 8.5

    # External QM codes (ORCA, Quantum ESPRESSO) run as a subprocess. ``command``
    # is the executable, optionally with a launcher prefix (e.g. "mpiexec -n 16
    # /path/to/pw.x"); None -> ASE's config file / PATH. It maps to the code's
    # ASE Profile (OrcaProfile / EspressoProfile).
    command: Optional[str] = None

    # ORCA (QM). orcasimpleinput is the "!" line; orcablocks is the "% ... end"
    # text (already newline-joined when several blocks are given). nprocs, when
    # set, is emitted as a leading "%pal nprocs N end" block.
    orcasimpleinput: str = "B3LYP def2-SVP"
    orcablocks: Optional[str] = None
    nprocs: Optional[int] = None

    # Quantum ESPRESSO (QM). pseudopotentials maps each element to its UPF file
    # (found in pseudo_dir). ecutwfc/ecutrho are the plane-wave and charge-density
    # cutoffs (Ry). kpts is a Monkhorst-Pack grid "k1 k2 k3" (None -> Gamma).
    # input_data holds any extra flat pw.x keywords; ASE routes each to its
    # &section. The force/stress flags (tprnfor/tstress) are injected when needed.
    pseudopotentials: Optional[dict] = None
    pseudo_dir: Optional[str] = None
    ecutwfc: Optional[float] = None
    ecutrho: Optional[float] = None
    kpts: Optional[str] = None
    input_data: Optional[dict] = None

    cell: Optional[str] = None           # "a b c" | "a b c al be ga" | 9 values
    pbc: str = "true"
    charge: int = 0
    multiplicity: int = 1

    temperature: float = 298.15
    timestep: float = 0.5
    nsteps: int = 10000
    traj_interval: int = 10

    # Thermostat (thermostatted jobs only, e.g. NVT). None -> the job's default.
    # Each thermostat reads its own coupling parameters below; the others are
    # ignored. NVE has no thermostat, so these are unused there.
    thermostat: Optional[str] = None     # nose_hoover | langevin | csvr
    tdamp: Optional[float] = None        # Nose-Hoover coupling time (fs); None -> auto
    tchain: int = 3                      # Nose-Hoover chain length
    tloop: int = 1                       # Nose-Hoover inner loops
    friction: Optional[float] = None     # Langevin friction (fs^-1); None -> 0.01
    taut: Optional[float] = None         # CSVR coupling time (fs); None -> auto
    seed: int = 42

    # Geometry optimization (relax job). optimizer picks the ASE algorithm; None
    # -> the job's default. fmax is the convergence threshold: the run stops when
    # the max force on any atom falls below it (eV/A). nsteps caps the iterations.
    optimizer: Optional[str] = None      # bfgs | lbfgs | fire
    fmax: float = 0.05

    # Biasing (PLUMED)
    plumed: Optional[str] = None
    plumed_log: str = "plumed.log"
    prev_steps: Optional[int] = None

    # Atom groups (MD; 0-based ASE indices, ranges "a-b", or a file of them).
    # freeze: held fixed with ASE FixAtoms. thermalize: fresh Maxwell-Boltzmann
    # momenta at the start of the run (e.g. the release of a frozen group), with
    # the group's net momentum removed.
    freeze: Optional[str] = None
    freeze_file: Optional[str] = None
    thermalize: Optional[str] = None
    thermalize_file: Optional[str] = None

    # Output (MD)
    traj: str = "equil"
    traj_format: str = "traj"
    wrap: bool = False
    log: str = "equil.log"
    last_frame: str = "last_frame.xyz"
    log_interval: Optional[int] = None   # None -> traj_interval
    # Lean trajectory: positions, cell and step only, every lean_interval steps.
    lean_traj: Optional[str] = None
    lean_interval: int = 50
    # Restart frame: positions, momenta, step and the thermostat RNG state, one
    # frame replaced atomically every restart_interval steps and at the end.
    restart_frame: Optional[str] = None
    restart_interval: int = 2000
    # Event monitor: definitions file (see md_tools.parse_events_text), checked
    # every event_stride steps; the last event_window steps are kept in memory.
    events: Optional[str] = None
    event_stride: int = 5
    event_window: int = 2000

    # Output (single-point): results written as extended-xyz with a
    # SinglePointCalculator holding the requested properties. sp_forces adds
    # forces (and stress when periodic); leave it off for an energy-only run,
    # which is cheaper for QM codes.
    sp_forces: bool = True
    sp_output: str = "singlepoint.extxyz"


# Legacy name kept for the flag/wizard front-ends that import it.
NVTConfig = JobConfig


@dataclass
class WrapConfig:
    """A post-processing job that wraps every frame into the primary cell."""

    input: str
    output: Optional[str] = None
