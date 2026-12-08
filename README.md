# ase-cli-tools

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24841724.svg)](https://doi.org/10.5281/zenodo.24841724)

**An interactive command-line toolkit for building and running computational
chemistry jobs with [ASE](https://wiki.fysik.dtu.dk/ase/).**

`ase-cli-tools` lets you assemble a tested ASE job — pick a calculator, an
ensemble/driver and any extras — either by answering a few arrow-key prompts or
by passing flags. It then writes a **self-contained, runnable Python script**
with your parameters baked in, which you can run immediately, submit to an HPC
queue, version-control and publish. The script *is* the record of what ran, so
your work stays reproducible.

The building blocks are predefined and tested, and assembled from modular
skeletons — in the spirit of ASE's own swappable calculators and dynamics. Now
the toolkit covers **NVT** (Nose-Hoover, Langevin or CSVR) and **NVE molecular
dynamics**, **single-point** energy & forces and **geometry optimization**
(BFGS/LBFGS/FIRE), with the **UMA**
(from [FairChem](https://github.com/facebookresearch/fairchem)), **MACE**
(from [ACEsuit](https://github.com/ACEsuit/mace)), **Orb**
(from [orb-models](https://github.com/orbital-materials/orb-models)) and **GRACE**
(from [tensorpotential](https://github.com/ICAMS/grace-tensorpotential))
potentials, with optional PLUMED biasing. It also drives the **ORCA** and
**Quantum ESPRESSO** QM codes and can generate **single-point** energy & forces
and **geometry optimization** jobs for any calculator. More calculators,
ensembles and job types are on the roadmap.

> **Status:** early prototype. Interfaces may change.

## Why use it

- **Interactive.** Run `ase-cli-tools` with no arguments and choose everything
  from arrow-key menus, typing paths, charge, temperature and so on as you go.
- **Scriptable.** The same jobs are available as plain flags for batch scripts
  and automation.
- **Reproducible.** Every job produces a standalone `.py` script with parameters
  (and any PLUMED input) embedded — keep it, rerun it, publish it.
- **Modular.** Calculators, ensembles and features are separate skeleton files
  listed in a registry; adding a new one does not touch the assembler.

## Installation

The base tool is lightweight — it only needs Python, [ASE](https://wiki.fysik.dtu.dk/ase/),
Typer and questionary, and that is enough to **generate** job scripts:

```bash
pip install -e .            # installs the `ase-cli-tools` command
```

Every calculator and the PLUMED biasing are **optional** backends: you only need
them to **run** the generated script for that kind of job. Install just the ones
you use (below), or, for a pinned environment with the base tool and the UMA
backend at once, use the bundled conda file (PLUMED is installed separately,
see "PLUMED biasing"):

```bash
conda env create -f environment.yml   # base tool + UMA backend (pinned)
conda activate ase-cli-tools
pip install -e .
```

### UMA backend (optional)

The UMA calculator (`--calculator uma`, the default) needs FairChem and PyTorch.
The pinned combination is fairchem-core 2.26.0 with torch 2.13, taken from
fairchem-core 2.26.0's own requirements (Python 3.11 or later, torch 2.13, ASE
3.26 or later); it has not yet been built and run with this tool on a GPU:

```bash
pip install fairchem-core==2.26.0 torch==2.13.0
```

The `torch==2.13.0` wheel pulls the CUDA build on Linux. For a CPU-only machine,
use the CPU wheel instead:

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

fairchem-core 2.26.0 selects its fast "nitro" inference settings by default;
they need CUDA and one of the checkpoints Nitro supports, and anything else runs
with the "multigpu" settings and a warning in the log (see `--inference-settings`
under "Long MD runs").

### MACE backend (optional)

The MACE calculators (`--calculator mace`) need the MACE suite. Install it from
source; the MACE-POLAR variant additionally needs `graph_electrostatics`:

```bash
git clone https://github.com/ACEsuit/mace.git
cd mace && git checkout main && pip install .
pip install git+https://github.com/WillBaldwin0/graph_electrostatics.git   # MACE-POLAR only
```

### Orb backend (optional)

The Orb calculators (`--calculator orb`) need the `orb-models` package. Model
weights are downloaded by name on first use, so no checkpoint file is required:

```bash
pip install orb-models
```

### GRACE backend (optional)

The GRACE calculator (`--calculator grace`) needs `tensorpotential` (which pulls
in TensorFlow). Weights download by name on first use, so no checkpoint file is
required:

```bash
pip install tensorpotential
# GPU TensorFlow (optional): pip install "tensorflow[and-cuda]<2.20"
```

### ORCA backend (optional)

The ORCA calculator (`--calculator orca`) talks to the **ORCA** quantum-chemistry
program, which is closed-source but free for academics — register on the
[ORCA forum](https://orcaforum.kofo.mpg.de/) to download the binaries. There is
no pip package: install ORCA yourself and make sure ASE can find the `orca`
binary, either by putting it on your `PATH`, configuring it in ASE's config file,
or passing `--command /full/path/to/orca` (which builds an `OrcaProfile`).
ASE is already a base dependency, so nothing else is needed to generate ORCA
scripts.

### Quantum ESPRESSO backend (optional)

The Quantum ESPRESSO calculator (`--calculator espresso`) talks to the open-source
[Quantum ESPRESSO](https://www.quantum-espresso.org/) `pw.x` executable, which
you install yourself (conda-forge `qe`, a distro package, or from source). You
also need pseudopotential UPF files — a good curated set is
[SSSP](https://www.materialscloud.org/discover/sssp/table/efficiency). Point the
tool at both with `--command /path/to/pw.x` (add an `mpiexec -n N` prefix for
parallel runs) and `--pseudo-dir /path/to/pseudopotentials`, or configure
`espresso` in ASE's config file and omit both. Only ASE is needed to generate the
scripts.

### PLUMED biasing (optional)

Biased runs (`--plumed`) need the PLUMED library and its Python interface.
For metadynamics (`METAD`) the conda-forge build is enough:

```bash
conda install -c conda-forge plumed=2.10.0 py-plumed=2.9.2
```

(conda-forge has `py-plumed` up to 2.9.2; the interface loads whichever PLUMED library is
installed, and this pair is the one the tests ran with.)

The conda-forge builds (checked: 2.9.2 and 2.10.0) are configured without the
optional modules, so **OPES** (`OPES_METAD`, `OPES_METAD_EXPLORE`) is missing
(`plumed config module opes` prints `opes off`). For OPES, build PLUMED from
source with the module switched on (a bare module name adds it to the default
set) and install the Python interface with pip against that library:

```bash
PREFIX=$HOME/software/plumed_opes               # any folder you can write to
curl -LO https://github.com/plumed/plumed2/releases/download/v2.10.0/plumed-src-2.10.0.tgz
tar xzf plumed-src-2.10.0.tgz && cd plumed-2.10.0
./configure --prefix=$PREFIX --enable-modules=opes
make -j 8 && make install
export PATH=$PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$PREFIX/lib:$LD_LIBRARY_PATH
export PLUMED_KERNEL=$PREFIX/lib/libplumedKernel.so   # .dylib on macOS
plumed config module opes                       # must print "opes on"
pip install plumed==2.10.0                      # the Python interface only
```

Keep the three `export` lines in the job script: the Python interface finds
the library through `PLUMED_KERNEL`.

## Usage

### Interactive (arrow keys)

Just run the command with no arguments and follow the prompts:

```bash
ase-cli-tools
```

You pick the job category, the ensemble, whether to bias it, the calculator and
its variant (the family member — a MACE/Orb variant, a UMA head, or a GRACE
model) and, where it applies, the precision from menus, then type the remaining
parameters — periodicity, cell, temperature, timestep, steps, recording interval
and so on. Every typed prompt shows its default in parentheses and accepts a
blank to use it. Charge and spin are only asked when the chosen calculator uses them
(ORCA, UMA `omol`, MACE-POLAR and Orb-v3-omol), and the Nose-Hoover thermostat parameters
are behind an optional step so you can leave them at their defaults. The wizard
exposes the same options as the flags, except the options for long MD runs
(device, inference settings, frozen and thermalized atoms, lean trajectory,
restart frames, events; see "Long MD runs"), which are flag-only for now.

You are never locked into a linear path. At **every** step you can go **back** to
change the previous answer — including the job type — or **quit** the whole
process: pick `↩ go back` / `✕ quit` on a menu, or type `<` / `!q` at a typed
prompt (Esc also quits). When all the questions are answered, a **review** screen
lists every field and its value; pick any one to change it (the job type aside,
since it decides which questions exist) and you return to the review. Changing a
structural choice — say the calculator — re-asks only the answers that depend on
it. When it looks right, choose *Write the script now*, and the tool writes it
and offers to run it.

### Flag-driven (scriptable)

```bash
# generate an NVT script (writes run_nvt.py)
ase-cli-tools md run --job nvt -c uma.pt -s mixture.xyz --cell "20 20 20" \
    --charge 0 --multiplicity 2 -T 498.15 -n 10000 --wrap

# the same job, biased: --plumed turns on biasing (input embedded in the script)
ase-cli-tools md run --job nvt -p plumed.dat -c uma.pt \
    -s mixture.xyz --cell "20 20 20" -T 498.15 -n 500000

# a non-molecular UMA head (no charge/spin): choose it with --variant
ase-cli-tools md run --job nvt -c uma.pt -s crystal.cif --cell "10 10 10" \
    --variant omat -T 300 -n 20000

# custom Nose-Hoover thermostat (omitted values fall back to the defaults)
ase-cli-tools md run --job nvt -c uma.pt -s mixture.xyz --cell "20 20 20" \
    -T 498.15 -n 10000 --tdamp 50 --tchain 5 --tloop 2

# a different NVT thermostat: Langevin (--friction) or CSVR/Bussi (--taut)
ase-cli-tools md run --job nvt --thermostat langevin -c uma.pt \
    -s mixture.xyz --cell "20 20 20" -T 498.15 -n 10000 --friction 0.02
ase-cli-tools md run --job nvt --thermostat csvr -c uma.pt \
    -s mixture.xyz --cell "20 20 20" -T 498.15 -n 10000 --taut 80

# NVE (microcanonical): no thermostat; -T only sets the initial velocities
ase-cli-tools md run --job nve -c uma.pt -s mixture.xyz --cell "20 20 20" \
    -T 300 -n 10000

# MACE instead of UMA: pick a variant with --variant (default mace_mp)
ase-cli-tools md run --job nvt --calculator mace --variant mace_mp -c mace.model \
    -s mixture.xyz --cell "20 20 20" --precision float32 --dispersion True -T 298.15 -n 10000

# MACE-POLAR: uses charge/spin and an optional external field
ase-cli-tools md run --job nvt --calculator mace --variant mace_polar -c polar.model \
    -s mixture.xyz --cell "20 20 20" --charge 0 --multiplicity 1 \
    --external-field "0 0 0.01" -T 298.15 -n 10000

# Orb (no checkpoint file needed): default variant orb_v3_omat
ase-cli-tools md run --job nvt --calculator orb -s crystal.cif --cell "10 10 10" \
    --precision float32-highest -T 300 -n 20000

# Orb-v3-omol: molecular model, uses charge/spin (like MACE-POLAR / UMA omol)
ase-cli-tools md run --job nvt --calculator orb --variant orb_v3_omol \
    -s molecule.xyz --charge 0 --multiplicity 1 --precision float32-high -T 298.15 -n 10000

# GRACE (no checkpoint file needed): pick a foundation model with --variant
ase-cli-tools md run --job nvt --calculator grace --variant GRACE-2L-OMAT-large-ft-E \
    -s crystal.cif --cell "10 10 10" -T 300 -n 20000

# single-point energy & forces (any calculator) -> writes singlepoint.extxyz
ase-cli-tools sp run --calculator uma -c uma.pt -s mol.xyz --pbc false
# energy only (cheaper; skips forces and stress)
ase-cli-tools sp run --calculator uma -c uma.pt -s mol.xyz --pbc false --forces False

# single-point with ORCA (QM): --orcasimpleinput is the "!" line, --nprocs sets
# the %pal block, and --orcablock adds a "% ... end" block (repeat for several)
ase-cli-tools sp run --calculator orca -s mol.xyz --pbc false \
    --charge 0 --multiplicity 1 --nprocs 16 \
    --orcasimpleinput "B3LYP def2-TZVP D3BJ TightSCF" \
    --orcablock "%scf maxiter 300 end" --orcablock "%method integrationgrid 3 end"

# ORCA can also drive MD (ab-initio MD): same ORCA flags on `md run`
ase-cli-tools md run --job nvt --calculator orca -s mol.xyz --pbc false \
    --orcasimpleinput "BP86 def2-SVP" --nprocs 16 -T 300 -n 500

# Quantum ESPRESSO single point: pseudopotentials + cutoffs + k-points
ase-cli-tools sp run --calculator espresso -s NaCl.cif --cell "5.64 5.64 5.64" \
    --command "mpiexec -n 16 /path/to/pw.x" --pseudo-dir /path/to/pseudos \
    --pseudo "Na=na_pbe_v1.5.uspp.F.UPF" --pseudo "Cl=cl_pbe_v1.4.uspp.F.UPF" \
    --ecutwfc 60 --ecutrho 480 --kpts "4 4 4" --input "occupations=smearing" \
    --input "smearing=mv" --input "degauss=0.01"

# QE geometry optimization (same calculator flags, on `relax run`)
ase-cli-tools relax run --calculator espresso -s NaCl.cif --cell "5.64 5.64 5.64" \
    --pseudo "Na=na.UPF" --pseudo "Cl=cl.UPF" --ecutwfc 60 --kpts "4 4 4" \
    --optimizer lbfgs --fmax 0.02

# QE with charge & spin: --multiplicity 3 sets nspin=2, tot_magnetization=2
ase-cli-tools sp run --calculator espresso -s O2.xyz --cell "12 12 12" \
    --pseudo "O=o.UPF" --ecutwfc 60 --charge 0 --multiplicity 3

# geometry optimization (positions only): pick the algorithm and force threshold
ase-cli-tools relax run --calculator uma -c uma.pt -s mol.xyz --pbc false \
    --optimizer bfgs --fmax 0.05
# LBFGS/FIRE and a tighter threshold; ORCA relaxation works too (adds EnGrad)
ase-cli-tools relax run --calculator orca -s mol.xyz --pbc false \
    --optimizer fire --fmax 0.02 --nprocs 16 --orcasimpleinput "B3LYP def2-SVP"

# wrap post-processing
ase-cli-tools postprocess wrap equil.traj

# preview instead of writing, or run immediately after writing
ase-cli-tools md run --job nvt -c uma.pt -s in.xyz --stdout
ase-cli-tools md run --job nvt -c uma.pt -s in.xyz --run
```

Every job writes a `.py` file by default (`-o` to name it), `--stdout` prints it
instead, and `--run` executes the freshly written script.

`--job` selects the ensemble: `nvt` (thermostatted, the default) or `nve`
(microcanonical, energy-conserving — `-T` there only sets the initial
velocities). For NVT, `--thermostat` picks the thermostat:

- **`nose_hoover`** (the default) — Nose-Hoover chain, tuned via `--tdamp`
  (coupling time in fs; omit for the auto value of `100*timestep`, at least
  20 fs), `--tchain` (chain length) and `--tloop` (inner loops).
- **`langevin`** — stochastic thermostat, coupling set by `--friction` in fs⁻¹
  (default `0.01`, i.e. 10 ps⁻¹). A typical range is `0.001`–`0.1` fs⁻¹
  (1–100 ps⁻¹). The generated script converts to ASE's internal units for you.
- **`csvr`** — canonical sampling through velocity rescaling
  (Bussi-Donadio-Parrinello), coupling time set by `--taut` (fs; omit for the
  same auto value as `--tdamp`).

`--seed` sets the RNG seed (default `42`) for the initial Maxwell-Boltzmann
velocities and for the random numbers of the CSVR and Langevin thermostats, so a
run is reproducible: the same seed gives the same trajectory on the same
hardware and software, and different seeds give independent runs.

`--calculator` chooses the backend (`uma`, `mace`, `orb`, `grace`, `orca`,
`espresso`), with `-c`/`--checkpoint` pointing at that backend's model file where
one is needed (MACE and UMA need one; Orb, GRACE, ORCA and Quantum ESPRESSO do
not — the QM codes use pseudopotentials/basis sets instead).
Every backend is a family, and **`--variant` (`-t`) picks the family member** —
its meaning depends on the calculator:

- **UMA** — the property head: `oc20` (catalysis), `oc22`/`oc25` (1p2 only),
  `omat` (inorganic materials), `omol` (molecules & polymers, the default;
  the only UMA head that uses `--charge`/`--multiplicity`), `odac` (MOFs), `omc`
  (molecular crystals).
- **MACE** — `mace_mp` (materials, the default; `--dispersion True` adds a D3
  correction), `mace_off` (organic molecules) or `mace_polar` (uses
  `--charge`/`--multiplicity` and an optional `--external-field "Ex Ey Ez"`).
- **Orb** — `orb_v3_omat` (Orb-v3-conservative-inf-omat, the default; materials)
  or `orb_v3_omol` (Orb-v3-conservative-omol; molecules, uses
  `--charge`/`--multiplicity`). Both load weights by name (no checkpoint file)
  and need `orb-models >= 0.5`.
- **GRACE** — a foundation model: `GRACE-1L-OMAT-medium-ft-E` (default),
  `GRACE-1L-OMAT-large-ft-E`, `GRACE-2L-OMAT-medium-ft-E`,
  `GRACE-2L-OMAT-large-ft-E` or `GRACE-3L-OMAT-large` (runs on TensorFlow).
- **ORCA** — the QM code; no variants. Configured by the ASE keywords
  `--orcasimpleinput` (the `!` line, default `B3LYP def2-SVP`) and repeated
  `--orcablock` (`% … end` blocks, joined with newlines). `--nprocs N` emits the
  `%pal nprocs N end` block for you, `--charge`/`--multiplicity` go straight to
  ORCA, and `--command` sets the binary path. Add dispersion in
  `--orcasimpleinput` (e.g. `D3BJ`), not via `--dispersion`.
- **Quantum ESPRESSO** — plane-wave DFT (`pw.x`); no variants. Repeated
  `--pseudo "El=file.UPF"` builds the pseudopotential map (required),
  `--pseudo-dir` locates the UPF files, `--ecutwfc` (Ry, required) and
  `--ecutrho` set the cutoffs and `--kpts "k1 k2 k3"` the Monkhorst-Pack grid
  (omit for Γ-only). `--charge`/`--multiplicity` map to QE keywords for you:
  `--charge` → `tot_charge`, and any non-singlet `--multiplicity` turns on spin
  polarization (`nspin=2`, `tot_magnetization = multiplicity − 1`; a singlet
  stays `nspin=1`). Anything else is a repeated `--input "key=value"` (flat
  `pw.x` keywords ASE routes to the right section — `smearing`, `occupations`,
  …; an explicit `--input` keyword overrides the auto-set ones). `--command` is
  the `pw.x` executable (with any `mpiexec` prefix); `--command` and
  `--pseudo-dir` are given together or not at all. The force/stress flags are
  added automatically when a job needs them.

Omit `--variant` to take the calculator's default. `--precision` sets the
floating-point precision for MACE (`float32`/`float64`, default `float64`) and
Orb (`float32-highest` — the recommended default — `float32-high` or `float64`);
omit it to take the calculator's default. Each backend or variant is a small
template plus one registry entry, so biasing, the thermostat and the output
options work the same across all of them.

The same calculator flags carry over to the other job types. `sp run` writes a
single-point script (energy always; forces — and stress if periodic — unless
`--forces False`, which is cheaper). `relax run` writes a geometry optimization:
`--optimizer` picks `bfgs` (default), `lbfgs` or `fire`, `--fmax` sets the
force-convergence threshold (default `0.05` eV/Å) and `--nsteps` caps the
iterations; it relaxes atomic positions only (cell fixed) and writes the path to
`opt.traj`, the step log to `opt.log` and the final structure to `optimized.xyz`.

### Long MD runs (flag-only options)

These `md run` options support long production runs in chunks. They are flags
only (the wizard does not ask for them yet). **Atom indices are 0-based** (ASE
order) everywhere; a list is written as indices and inclusive ranges, separated
by commas or blanks, e.g. `0-19,25`; in a file, `#` starts a comment.

**Device.** `--device auto|cuda|cpu` (default `auto`). With `cuda`, a UMA script
stops before the first step unless PyTorch can allocate memory on the GPU; it
never runs on the CPU instead. With `auto` and no usable GPU it prints a
`WARNING` block and runs on the CPU.

**UMA inference settings.** `--inference-settings NAME` (UMA only; also on
`sp run` and `relax run`) passes one of FairChem's named settings (fairchem-core
2.26.0: `default` (= `nitro`), `nitro`, `multigpu`, `high-precision`, `batch`,
`traineval`); omit it for FairChem's default. After a warm-up call the script
prints the settings requested and those in use:

```
[uma] inference settings requested: FairChem default; in use: ...; device: cuda
```

FairChem itself logs `Running (...) with inference settings: <name>`, or, when
Nitro cannot serve a request, `UMA Nitro cannot serve this request: ...` and
then runs the `multigpu` settings. Two side effects of fairchem-core 2.26.0 to
know about: loading a model reseeds NumPy's global random generator (seed 41),
which is why the generated scripts give the thermostats their own seeded
generator; and FairChem caches the checkpoint's md5 in a file
`<checkpoint>.md5` beside the checkpoint when that folder is writable.

**PLUMED input.** `--plumed FILE` reads the file when the script is generated
and embeds it **one action per line** (continuation blocks `...` joined,
comments and blank lines dropped, nothing after `ENDPLUMED`), together with the
file's name and md5. At run time the embedded copy is what runs; if the file is
in the working directory and its md5 has changed, the script stops and asks to
be regenerated. Refused when generating: `INCLUDE`, a `RESTART` action or
`RESTART=` keyword (the script switches PLUMED's restart on and off itself) and
`UNITS NATURAL`.

**Restart frames.** `--restart-frame restart.traj --restart-interval N` writes
one frame every `N` steps and at the end of the run: positions, cell, momenta,
the absolute step, the seed and, for CSVR and Langevin, the state of the
thermostat's random generator. The file is replaced atomically (written to
`restart.traj.tmp`, then renamed), so a run killed at any moment leaves a
complete frame. Continue with the same command plus `-r restart.traj` (and
without `-s`); `-n` is then the number of *further* steps. The step count goes
on from the frame (log, trajectories, PLUMED's step), and outputs of the
continuation get new names, `<name>_from<step><ext>` (e.g.
`equil_from2000.log`), so nothing earlier is renamed or overwritten. The lean
trajectory is appended to when it ends at the frame's step, otherwise a
`_from<step>` file is started. `-r` with an ordinary structure file
(e.g. `last_frame.extxyz`) still works as before; `--prev-steps` then gives the
previous step count for PLUMED.

What a restart from a restart frame restores, per thermostat (ASE 3.29):

| `--job` / `--thermostat` | what the integrator carries between steps | after a restart |
|---|---|---|
| `nvt --thermostat csvr` (ASE `Bussi`) | the random generator; a diagnostic sum `transferred_energy` | exact: positions, momenta and the generator state are restored; `transferred_energy` starts again at 0 |
| `nvt --thermostat langevin` | the random generator | exact: positions, momenta and the generator state are restored |
| `nvt --thermostat nose_hoover` (ASE `NoseHooverChainNVT`) | the chain positions and momenta (`_eta`, `_p_eta`) | not exact: the chain variables are not saved and start again at 0 |
| `nve` (velocity Verlet) | nothing | exact |

"Exact" means the 2 x N run reproduces the 2N run in one go (tested to 1e-10 Å
with a Lennard-Jones calculator on the CPU); on a GPU, floating-point
non-determinism can still make long runs diverge.

**Biased restarts.** Before PLUMED starts on a restart, the script checks the
bias files of every `METAD` and `OPES_METAD`/`OPES_METAD_EXPLORE` action
against the restart step, prints one `[plumed restart]` line per check and
stops, without changing any file, on an error:

- `METAD`: the `FILE` (default `HILLS`) must exist and hold no hill after the
  restart time; a count different from `step // PACE` is a warning.
- OPES: the state file must exist and must have been written at the restart
  time. For this the input needs `STATE_WFILE=...`, `STATE_RFILE=` the same
  file and `STATE_WSTRIDE` (and no `STORE_STATES`); with restart frames,
  `STATE_WSTRIDE` must equal `--restart-interval` and `-n` must be a multiple
  of it. The generator refuses the input otherwise. Kernels in `FILE` (default `KERNELS`) after the restart
  time give a warning.
- Numbers in these files are read by column, so give `PRINT`, `METAD` and
  OPES a `FMT` with a width (e.g. `FMT=%20.12f`); without one, columns can
  run together and the check stops with a hint.

PLUMED skips the bias update at the first step of each run, so the joint
deposits no extra hill or kernel; the `COLVAR` line of the joint step appears
once at the end of the first run and once at the start of the next. On the
restart, the bias of that step already contains the hill or kernel deposited
at it. For `METAD` this raises only the bias value (a Gaussian has no gradient
at its centre), and the trajectory continues exactly. **An OPES restart is
consistent but not exact**: the new kernel changes OPES's normalised estimate
and with it the force of the first step after the restart, so the runs drift
apart slowly (in the tests about 1e-5 Å after one step, 3e-4 Å after 200 steps),
while the kernels, their times and the state file are the same.

**Frozen atoms and thermalized groups.** `--freeze 0-19` (or `--freeze-file
f.txt`) holds atoms fixed with ASE `FixAtoms`; their momenta are zero and the
degrees of freedom are counted for the temperature. `--thermalize 0-19` (or
`--thermalize-file`) draws fresh Maxwell-Boltzmann momenta at `-T` for those
atoms at the start of the run and removes their net momentum, e.g. to release
a frozen group on a restart (restart without `--freeze`, with `--thermalize`).
A frozen and a thermalized set must not overlap.

**Writers.** The full trajectory (`--traj-interval`, positions, momenta,
energies, forces) stays the default; `--traj-interval 0` switches it off.
`--lean-traj lean.traj --lean-interval N` writes positions, cell and step only.
`--log-interval N` sets the log cadence (default: `--traj-interval`).

**Events.** `--events events.txt` watches distances during the run. Each line
is

```
name  d   i j      <|>  threshold  n
name  dd  i j k l  <|>  threshold  n
```

with `d` the distance i-j and `dd` the difference d(i,j) - d(k,l) (Å, minimum
image in periodic cells), and `<` or `>` the side of the threshold that counts
as the event; it fires when the value stays on that side for `n` consecutive
checks. Checks run every `--event-stride` steps (default 5),
and the frames of the last `--event-window` steps (default 2000; positions and
momenta, one every stride) are kept in memory. When an event fires, they are
written to `events/event_<step>.traj` and a line to `events/events.log`; the
run goes on, and the event fires again only after `n` checks on the other side
of the threshold.

**Example: a biased run in chunks.**

```bash
# chunk 1
ase-cli-tools md run --job nvt --thermostat csvr --taut 100 -c uma.pt -s box.xyz \
    --cell "20 20 20" --charge 0 --multiplicity 1 -T 300 --timestep 0.5 -n 2000 \
    --device cuda --plumed plumed.dat --traj-interval 0 --log-interval 50 \
    --lean-traj lean.traj --lean-interval 50 \
    --restart-frame restart.traj --restart-interval 2000 -o chunk1.py
# chunk 2 and later: same options, -r instead of -s
ase-cli-tools md run --job nvt --thermostat csvr --taut 100 -c uma.pt -r restart.traj \
    --cell "20 20 20" --charge 0 --multiplicity 1 -T 300 --timestep 0.5 -n 2000 \
    --device cuda --plumed plumed.dat --traj-interval 0 --log-interval 50 \
    --lean-traj lean.traj --lean-interval 50 \
    --restart-frame restart.traj --restart-interval 2000 -o chunk.py
```

**Tests.** `python -m unittest discover -s tests -t . -v` from the repository
root runs the unit tests and short MD runs with ASE's Lennard-Jones calculator
(`--calculator lj`, no model file, no GPU); the PLUMED runs are skipped, with
the reason printed, when PLUMED or its OPES module is missing (only an unknown
`OPES_METAD_EXPLORE` action counts as missing; a probe line refused for another
reason fails a test). To run the OPES tests with a PLUMED built from source,
export `PLUMED_KERNEL=<prefix>/lib/libplumedKernel.so` (`.dylib` on macOS)
before running them.

Command layout:

```
ase-cli-tools
├── md
│   └── run          -> generate an MD script; --job selects the ensemble
│                       (nvt, nve), --thermostat the NVT thermostat, --variant
│                       the calculator member, --plumed biasing
├── sp
│   └── run          -> generate a single-point energy & forces script for any
│                       calculator (ORCA is the natural QM backend)
├── relax
│   └── run          -> generate a geometry-optimization script; --optimizer
│                       picks BFGS/LBFGS/FIRE, --fmax the force threshold
└── postprocess
    └── wrap         -> generate a trajectory-wrapping script
```

Biasing is an **option on a job** (`--plumed`), not a job of its own — so it
applies uniformly to any ensemble as they are added.

## How to cite

If you use ase-cli-tools, please cite the version you used; GitHub's "Cite this repository"
button (from `CITATION.cff`) gives the reference. Version 0.1.0:

> Makhmudov, A. (2026). ase-cli-tools (Version 0.1.0). Zenodo. https://doi.org/10.5281/zenodo.24841725

In a paper, cite the version you used, as above. To refer to the project as a whole (all versions,
always resolving to the latest), use the concept DOI https://doi.org/10.5281/zenodo.24841724.

Please also cite ASE and the calculators and potentials your scripts use.

## Roadmap

Calculators:

- [x] MACE
- [x] Orb
- [x] GRACE
- [x] ORCA
- [x] Quantum ESPRESSO
- [ ] CP2K
- [ ] VASP

Jobs / ensembles:

- [x] NVT thermostats: Nose-Hoover chain, Langevin, CSVR (Bussi)
- [x] NVE molecular dynamics
- [x] Single-point energy & forces (any calculator)
- [x] Geometry optimization (BFGS / LBFGS / FIRE; positions only)
- [ ] NPT molecular dynamics and barostats
- [ ] Frequency (vibrational) calculations
- [ ] Cell relaxation (positions + cell, via ASE Filters)

Tools / commands:

- [ ] `build` — create starting systems from within the CLI (molecules from
  SMILES/name, bulk crystals, surfaces/slabs, supercells, solvated/packed
  boxes), writing a structure file the other commands consume
- [ ] `workflows` — chain jobs into a single reproducible pipeline (e.g. build →
  relax → MD → post-process), so multi-step studies are one artifact
