# Notes for agents working on delta-fock

delta-fock is quantum chemistry from scratch in Rust (RHF, gradients, response, transition
states), with ML and RL experiments in `ml/`. Start with [README.md](README.md) and
[docs/GUIDE.md](docs/GUIDE.md).

## Record research in `docs/research/`

Every investigation gets a write-up in [docs/research/](docs/research/). That includes
experiments, benchmarks, comparisons, ablations, and negative or inconclusive results.
Plain refactors and bug fixes with no research question need only a commit message.

- **Filename:** `docs/research/YYYY-MM-DD-<slug>.md`. The date is the day the work
  started and never changes. The slug is 3–7 lowercase hyphenated words naming the
  subject, not the result. Example:
  `docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md`.
- **Start the entry when the work starts** (`status: in-progress`) and update it as
  results come in, so a context reset or handoff loses nothing.
- **Copy [docs/research/TEMPLATE.md](docs/research/TEMPLATE.md)**: YAML front matter,
  then Summary, Question, Setup, Results, What did not work, Caveats, Reproduce, Files,
  Next steps.
- **Add a row to the index** in [docs/research/README.md](docs/research/README.md),
  newest first, and keep its status current.
- **Every number must trace to a file in the repo or a command under Reproduce.** Raw
  results go in `ml/results/<topic>/<experiment>_<subject>[_<setting>…]_s<seed>.json`.
- **Never rename an entry.** Follow-up work is a new entry that lists the old one under
  `follows:`.

The full convention, tag list and rules are in
[docs/research/README.md](docs/research/README.md). Before starting new work, read the
index and the latest entries on the topic, especially their Next steps.

## Working conventions

- Build and test with `cargo build --release` and `cargo test --release`. Keep
  `cargo fmt` and `cargo clippy` clean.
- Use atomic units (bohr, hartree) internally. Convert only at input and output.
- Validate new methods against PySCF. Reference generators are in `scripts/gen_refs*.py`
  and write to `tests/reference/`. Run them with
  `uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0 python scripts/<script>.py`.
  The `ml/` environment (`cd ml && uv sync`, Python below 3.14) has torch only.
- PySCF's `harmonic_analysis` uses integer mass numbers by default. Pass isotopic masses
  when comparing with `delta_fock::hessian`.
- The SCF noise floor is about |FPS − SPF| ≈ 10⁻¹⁰. Line searches near minima are limited
  by it, so use gradient tolerances around 5×10⁻⁵ for relaxations.
- Exact relaxations of 6–7 atom molecules in 6-31G\* take minutes each. Run long jobs in
  the background.
- When you add a module, describe it in [docs/GUIDE.md](docs/GUIDE.md) and add its test
  file to the table there. Findings go in `docs/research/`, not in the guide.
