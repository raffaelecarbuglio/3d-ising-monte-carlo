# Minimal 3D Z2 gauge simulation

This is a separate C11 implementation of the pure Z2 gauge model on a cubic
periodic lattice, with coupling J = 1. It shares the repository's PCG32
implementation in `../rng.c` and `../rng.h` with the Ising simulator.

## Build and run

```bash
make z2
make test-z2
./z2 z2_gauge/input_example.dat
```

Run these commands from the repository root. After the first build, edit
`z2_gauge/input_example.dat` and run the last command.
The example is a short demonstration, not a production run or an assessment
of adequate thermalisation. An existing data file is never overwritten:
choose a different `data_file` for each new run.

## Run on Magellano

Build with `make z2` on a compute node, then submit the pilot from the repository:

```bash
bash submit_campaign.sh campaigns/z2_pilot.conf
```

Each size has its own Slurm array. The pilot saves ordered (`r0`) and random
(`r1`) energy histories. Use `sacct -j JOB_ID -X -o JobID,State,Elapsed`
to check replica times. Once the pilot supports the runtime and thermalization
settings in `campaigns/z2_clean.conf`, submit it with the same launcher.
Choose a fresh `BASE_SEED` for a new batch, or use
`bash submit_campaign.sh --retry BATCH` to rerun incomplete replicas.

### Full-proposal thermalization check

After rebuilding with `make -B z2`, run
`bash submit_campaign.sh campaigns/z2_p100_500k.conf` for L=64 at beta=0.760856.
The array splits 50 million sweeps into 100 replicas of 500,000 sweeps.
`START=balanced` requires an even replica count and randomly selects half
for ordered starts using the first seed at that point. The rest start random.
With `N_THERM=0` and `MEASURE_EVERY=20`, each complete history contains
25,000 measurements starting at sweep 20. Compare the two groups before
choosing how much of each history to discard.

## Restart from a saved configuration

Z2 saves the links and the sweep count every
100,000 production sweeps and at the end. Campaigns set this field automatically.

After the original job stops, copy its input. Set `start = restart`,
`n_therm = 0`, a fresh `seed`, and the number of additional `n_sweeps`.
Keep the same `config_file` and choose a new `data_file`. Run `./z2 restart.in`
(on a compute node for long runs). The fresh seed starts the random generator
and the header records the saved sweep count as `initial_sweep`. If a job was
interrupted, use the original measurements only through that saved sweep
when combining the two segments.

## Files and suggested reading order

1. `z2.h`: the lattice and the public functions.
2. `z2.c`: neighbours, plaquettes, energy, and the Metropolis sweep.
3. `main_z2.c`: input, thermalisation, and measurement output.
4. `analyze_energy.py`: energy cumulants and their statistical errors.
5. `../tests/test_z2.c`: small checks of the physics and periodic boundaries.

The root `Makefile` builds both simulators with `make` and runs both C test
suites with `make test`. `make test-z2` runs only the gauge checks.
`make clean` removes build files; energy measurements survive.

## Lattice and energy

There are L^3 sites, 3 L^3 links, and 3 L^3 plaquettes.
The site index is `(z * L + y) * L + x`. The three links leaving that site
in the positive x, y, z directions are `links[3 * site + mu]`, for
`mu = 0, 1, 2`. Each physical link is stored once. Its value is +1 or -1,
and traversing it backwards uses the same value.

`z2_plaquette(g, site, mu, nu)` multiplies the four links around the square
starting at `site` in the positive `mu` and `nu` directions:

```text
P_mu,nu(site) = u_mu(site) * u_nu(site + mu)
             * u_mu(site + nu) * u_nu(site).
```

The total energy is `E = -sum_p P_p`; the equilibrium weight is
`exp(-beta * E)`. Each plaquette is counted once. The energy change for
flipping one link is twice the sum of the four plaquettes containing it.
Those plaquettes start at `site` and `site - nu` for each `nu != mu`.

## Meaning of a sweep

One sweep visits all 3 L^3 links in a fixed order. With probability p the
simulator proposes a flip at the current link. It accepts a proposed flip
if dE <= 0 and otherwise with probability `exp(-beta * dE)`.

The default p=0.5 uses the original random bit and preserves the old
trajectories for a fixed seed. At p=1 every link gets a proposal, with
no random draw for the proposal decision. The Metropolis acceptance rule
is unchanged. For beta=0 the simulator rejects p=1 because flipping every
link would restore every plaquette at the end of each sweep.

The run summary prints the fraction of proposed flips accepted during
production. Skipped visits are excluded.

## Input

Keep these required fields in order, without comments.

```text
L = 8
beta = 0.75
n_therm = 1000
n_sweeps = 5000
measure_every = 10
seed = 12345
start = ordered
config_file = data/z2_config.dat
data_file = data/z2_energy.dat
```

- `L`: integer from 2 to 512. The lattice stores 3 links and 6 neighbor indices per site.
- `beta`: finite, nonnegative inverse temperature.
- `n_therm`: nonnegative number of sweeps to discard before production.
- `n_sweeps`: positive number of production sweeps.
- `measure_every`: integer from 1 to `n_sweeps`. If it does not divide
  `n_sweeps`, the final incomplete measurement interval produces no row.
- `seed`: nonnegative integer used by the existing PCG32 implementation.
- `start`: `ordered`, `random`, or `restart` from `config_file`.
- `data_file`: a new output filename, without spaces. Its parent directory
  must already exist. Paths are relative to the directory you run from.

Optionally append `proposal_probability = 1` after `data_file`. In a
campaign use `PROPOSAL_PROBABILITY=1`. The allowed range is 0 < p <= 1.
The same p applies during thermalization and production. Keep this field
when restarting a run. The data header records p.

The sweep counts and seed must fit in a C `int`. The lattice-size bound keeps
link indices and total energies within the same integer type.

## Measurements

The header records the run parameters. Each data row contains the exact
integer total energy. Data row `k` corresponds to production sweep
`initial_sweep + k * measure_every`, with the first data row numbered 1. Divide the energy
by `3 * L**3` to get the energy per plaquette. Output is flushed every 1024
measurements and when the file closes.

## Analyze the energy

```bash
python3 z2_gauge/analyze_energy.py data/z2_energy.dat --block-size 50
```

The script reports `C3 = <(E - <E>)^3> / L^3` and
`C4 = (<(E - <E>)^4> - 3 * <(E - <E>)^2>^2) / L^3`.
It accepts `.dat` and `.dat.gz`, including older pilot files with three
columns (`sweep total_energy acceptance`). To pool replicas, pass their
files together. They must share `L`, `beta`, `measure_every` and
`proposal_probability`, with distinct seeds. Headers without the proposal
field are read as p=0.5.

`--block-size` counts measurements. With `measure_every = 10`, a block of
50 measurements spans 500 sweeps. Choose the block size by checking that the
errors stabilize as you increase it. `--discard N` skips the first `N`
saved measurements in each replica, useful for pilots with `n_therm = 0`.

The script reads a chunk at a time and keeps four sums of powers of the
individual energies per complete block. It estimates errors by dropping one
block at a time and recomputing both cumulants. Blocks stay within a replica,
and any incomplete final block is dropped. Use `--blocks-out blocks.txt`
to save the sums for later resampling.

## Checks

`make test-z2` checks:

- All links +1 give E = -3 L^3; one isolated flip raises E by 8.
- Local dE equals the difference of full energies for every link of random
  lattices with L = 2, 3, 4, including links across periodic boundaries.
- Flipping the six links touching any site leaves every plaquette unchanged.
- At beta=0 the measured energy moments agree with the independent-link
  expectations, rather than remaining frozen after each sweep.

The implementation was also checked against enumeration of all 2^24 link
assignments on the L=2 lattice. At beta = 0.25, 0.50, and 0.75, simulated
first and second energy moments agreed with the exact results within 1.3
estimated standard errors (using blocks of 500 sweeps). Address and undefined
behaviour checks passed; leak detection could not run in this environment.
