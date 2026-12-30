# Contributing to ToOp

Thank you for your interest in contributing to ToOp! This guide will help you understand our development workflow and contribution process.

## Local Development Setup

Furthermore, we recommend the use of Visual Studio Code as you IDE including its Python Extension for an integrated test environment.
If you want to run all tests locally, you also need `Docker`.

### Getting Started

Clone the repository
```bash
   git clone https://github.com/eliagroup/ToOp.git
   cd ToOp
```
and install dependencies by running
```bash
  uv sync --all-groups
```

### Test installation

VS Code should automatically detect all tests on the Test tab.
Alternatively, you can run all tests via the terminal by running
```bash
   uv run pytest
```
or the test of some package via
```bash
   uv run pytest packages/<package_name>_pkg/tests
```

To get the same coverage numbers as CI, see [Coverage](#coverage).

## Reporting bugs and proposing enhancements

We track bugs and enhancements in [GitHub issues](https://github.com/eliagroup/ToOp/issues). Search open and closed
issues first; if one already describes your case, add to it instead of opening a new one. A pull request that resolves
an issue names it with `Fixes #<n>`.

### Bugs

Open an issue with the `bug` label and include:

- the ToOp version or commit and how you run it (Python API or Kafka),
- the smallest grid and steps that reproduce the problem (case14 or a synthetic network is ideal; do not attach
  confidential grid data),
- what you expected, what happened, and the full traceback or log,
- your environment: OS, Python version, CPU or GPU.

Do not report security vulnerabilities in a public issue; follow the
[security policy](https://github.com/eliagroup/ToOp/blob/main/SECURITY.md) instead.

### Enhancements

Open an issue with the `enhancement` label. Describe the problem before the solution: what you want to do with ToOp,
what stops you today, and which operational constraints apply.

Larger changes, such as a new kind of remedial action, a change to the interfaces between packages, or adding or
dropping a dependency, are decided in an architecture decision record (ADR). ADRs live in
[`docs/architecture/decision-drafts/`](https://github.com/eliagroup/ToOp/tree/main/docs/architecture/decision-drafts),
one folder per decision (see [Design decisions](./architecture/README.md#design-decisions)). Check them first, as many
roadmap items already have one. To propose a new decision or change an existing one, open an issue referring to the ADR and start the conversation. Larger changes like this get the additional `adr` label.

## Contributing via Pull Requests

We use [trunk-based development](https://trunkbaseddevelopment.com/), where **`main`** refers to the stable trunk branch containing all development and releases.

The contribution guidelines differ slightly between internal and external developers.
As an external developer, you can fork our repository and contribute to code via pull requests.
Make sure to name pull request according to our [commit message standard](./contribution_guide.md#pr-commit-message-standards) as CI validation will fail otherwise.

### Contributing with AI/LLM tools

You may use AI coding assistants, but:

- You are fully responsible for all contributed code, whether written manually or generated.
- You must understand and be able to explain every submitted change.
- A human must always review, validate, and approve the final contribution.
- Do not use AI to interact with maintainers on your behalf. Improving grammar or clarity of your message is permitted.
- Fully autonomous AI agents that open PRs without human review are not allowed and PRs will be rejected.

### Acknowledgements
This AI contribution guide is mainly based on SymPy and SciPy developers' AI policies. We thank them for their contribution.

### Branching for Development
You are advised to name branches in accordance with your goal.
For that, we provide [commit message types](./contribution_guide.md#commit-types). For example, if you develop a new feature you can name your branch:

**Feature Development**: Create feature branches from `main`
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-feature-name
   ```

**Bug Fixes**: Create fix branches from `main`
   ```bash
   git checkout main
   git pull origin main
   git checkout -b fix/fix-description
   ```

### Standard PR workflow for external developers

1. **Fork and install**:
   ```bash
   python3.14 -m venv .venv
   source .venv/bin/activate
   git clone https://github.com/<your-username>/ToOp.git
   cd ToOp
   uv sync
   uv run prek install
   ```

2. **Add our repo to merge updates**:
   ```bash
   git remote add upstream https://github.com/eliagroup/ToOp.git
   ```

3. **Create a branch from `main`**:
   ```bash
   git checkout main
   git pull upstream main
   git checkout -b feat/your-change
   ```

4. **Implement and validate** (tests, coverage + checks):
   ```bash
   git fetch upstream main
   COMPARE_BRANCH=upstream/main scripts/check_coverage.sh
   uv run prek run --all-files
   ```
   See [Coverage](#coverage) for what the coverage script checks.

5. **Sync with upstream before pushing to your fork**:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

6. **Commit your change**:
We require [Conventional Commits](https://www.conventionalcommits.org/) and [Developer Certificate of Origin (DCO)](./contribution_guide.md#developer-certificate-of-origin) for each commit to the main branch.
Note that these commit messages are based on all commit messages within your PR, which will be squashed before a merge into main.
You will make your life easier by adhering to conventional commits throughout all your commits.
   You can do so by using the `-s` flag when committing.
      ```bash
      git add <files>
      git commit -s
      ```

6. **Push to your fork and open a PR to `main`**:
   ```bash
   git push --set-upstream origin feat/your-change
   ```

### Acceptance Criteria for PRs

- Single purpose: Each PR should contain one type of change - either a feature, a bugfix, or a refactor. Avoid mixing different types of changes in a single PR
- PR description should be meaningful but concise. Use the following template:

- Title of the pull request must conform to the [conventional commit spec](./contribution_guide.md#pr-commit-message-standards). It will be used for the squashed commit message of a PR.
- Pull request squash commit message has to include **Developer Certificate of Origin**. Under some circumstances GitHub automatically adds author's signature, but in some cases it has to be added manually.
- Code must pass all pre-commit hooks `uv run prek run --all-files`.
- Tests must pass.
   - Coverage of the whole code base must stay at 90% or more, and we aim for 100%.
   - Coverage of the lines the PR adds or changes must be 99% or more.
   - Both are checked by CI; check them locally with `scripts/check_coverage.sh`
     (see [Coverage](#coverage)).
- Documentation should be updated if needed

### PR Commit Message Standards

We require [Conventional Commits](https://www.conventionalcommits.org/) and Developer Certificate of Origin (DCO) for each commit in the main branch. These commits are created when a pull request is squashed into the main branch.

Such a pull request's commit message must follow this format:

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]

Signed-off-by: FirstName LastName <something@example.org>
```

##### Commit Types

- `feat`: A new feature
- `fix`: A bug fix
- `docs`: Documentation only changes
- `style`: Changes that do not affect the meaning of the code
- `refactor`: A code change that neither fixes a bug nor adds a feature
- `perf`: A code change that improves performance
- `test`: Adding missing tests or correcting existing tests
- `chore`: Changes to the build process or auxiliary tools

### Developer Certificate of Origin

The last line of the commit message certifies the origin of the code that will be committed.
This means that you certify you have the rights to submit this work under this project's open source license (see [Git docs](https://git-scm.com/docs/git-config#Documentation/git-config.txt-formatsignOff)).

##### Examples

```bash
feat: add user authentication system

Signed-off-by: FirstName LastName <something@example.org>
---------------------------------------------------------

fix(api): resolve memory leak in data processing

Signed-off-by: FirstName LastName <something@example.org>
---------------------------------------------------------

docs: update installation instructions

Signed-off-by: FirstName LastName <something@example.org>
```

### Commit Message Validation

Commit messages are *not* validated but the final squashed commit of your PR will be. For that, we use [Commitizen](https://commitizen-tools.github.io/commitizen/) with the conventional commits standard.

## Writing tests

These rules apply to humans and coding agents alike. Ruff does not lint `tests/`, so reviewers check them by hand.

### Structure

- **Mirror `src/`.** The test for `toop_engine_x/a/b.py` lives in `packages/x_pkg/tests/a/test_b.py`. Look for an existing module before creating a new one.
- **One behaviour per test.** Arrange, act, assert. If a test needs a paragraph to explain, or grows past a screen, split it.
- **Name the behaviour, not the function.** Use `test_<unit>_<does_what>_<when>`, so a failing name reads as a bug report.

  | Good | Not good |
  | --- | --- |
  | `test_get_busbar_bus_breaker_buses_maps_branch_ends_to_their_busbar` | `test_main` |
  | `test_update_static_information_removes_busbar_data_when_disabled` | `test_preprocess_net_step1` |
  | | `test_switching_tables_V2` |

  See `contingency_analysis_pkg/tests/powsybl/test_ca_powsybl_helpers.py` and
  `topology_optimizer_pkg/tests/dc/genetic_functions/test_initialization.py` for the style we want.
- **Assert values.** A test must fail when the behaviour breaks. `assert True`, `assert result is not None` on its own,
  or "it did not raise" are not tests. Compare against expected numbers, shapes, ids or a reference implementation
  (e.g. `dc_solver_pkg/tests/numpy_reference.py`).
- **Do not weaken tests to make them pass.** Changing an expected value, widening a tolerance, adding `skip`/`xfail` or deleting
  a test needs a reason in the PR description.

### Fixtures

- **Reuse before you create.** Each package's `tests/conftest.py` already provides grids, preprocessed folders, `StaticInformation`,
  N-1 definitions and Kafka setups. Search it before writing a new fixture, and extend an existing one rather than copying it.
- **Expensive data once, copies per test.** A session-scoped `_name` fixture builds the data; a function-scoped `name` fixture
  returns a copy, so tests can mutate it safely:

  ```python
  @pytest.fixture(scope="session")
  def _powsybl_case57_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
      temp_dir = tmp_path_factory.mktemp("powsybl_case57")
      case57_data_powsybl(temp_dir)
      return temp_dir


  @pytest.fixture
  def powsybl_case57_folder(_powsybl_case57_folder: Path, tmp_path: Path) -> Path:
      shutil.copytree(_powsybl_case57_folder, tmp_path, dirs_exist_ok=True)
      return tmp_path
  ```

- **Smallest grid that shows the behaviour.** Use case14 or a synthetic network before case57, Oberrhein or real UCTE/CGMES data.
- Fixture names describe content (`powsybl_case57_folder`, `jax_inputs_oberrhein`), never `test_*`, `data1` or `..._V2`.

### Cost tiers and the development loop

A fast loop lets you, and coding agents, iterate in seconds instead of minutes:

1. Run the single test you are working on: `uv run pytest packages/<pkg>/tests/<path>::<test_name>`.
2. Run its module, then the package: `uv run pytest packages/<pkg>/tests`.
3. Run the full suite (`uv run pytest -n auto --dist loadgroup`) only before opening the PR, or leave it to CI.

Know what a test costs before you add it:

- **Pure unit tests** (plain functions, small arrays, case14) should run in well under a second. Prefer this tier.
- **JAX tests** pay compilation on first call. Reuse compiled shapes and avoid parametrizing over many shapes.
  Set `JAX_PLATFORMS=cpu` without a GPU.
- **Service tests** need Docker (Kafka). Group Kafka tests with `@pytest.mark.xdist_group("kafka")`.
- Give slow tests an explicit `@pytest.mark.timeout(...)`.

### Coverage

CI checks two coverage gates:

| Check | Threshold | Configured in |
| --- | --- | --- |
| Coverage of each package and of the whole code base | 90% | `fail_under` in `.coveragerc` |
| Coverage of the lines the PR adds or changes | 99% | `[tool.diff_cover]` in `pyproject.toml` |

Coverage is measured on `packages/*/src` only. Notebooks and tests are not measured. The CI summary of each run shows
the coverage of every file and the coverage of the changed lines, with the lines that are not covered. Those lines are
also marked as errors in the "Files changed" view of the PR.

To get the same numbers locally, fetch the current `main` and run the coverage script:

```bash
git fetch origin main
scripts/check_coverage.sh                                     # all packages, like CI
scripts/check_coverage.sh interfaces_pkg                      # one package, faster while you iterate
COMPARE_BRANCH=upstream/main scripts/check_coverage.sh        # in a fork, compare with the upstream main
```

The script runs the tests of each package with coverage of that package only, as CI does, so code that another
package's tests run does not count. It prints the coverage of each package and of the code base and writes
`coverage.xml`, then runs [diff-cover](https://github.com/Bachmann1234/diff_cover) on it. diff-cover compares your branch, including
staged and unstaged changes, with `origin/main` and lists the changed lines no test runs. With one package, both gates
only see that package. It exits with an error if either gate fails.

If you already have a `coverage.xml`, run only the second gate:

```bash
uv run diff-cover coverage.xml --config-file pyproject.toml
uv run diff-cover coverage.xml --config-file pyproject.toml --format html:diff-coverage.html  # annotated source
```

Treat coverage as a signal for untested behaviour, not as a target to hit with assertion-free tests. Excluding lines
with `# pragma: no cover` needs a reason in the PR description.

## Naming & documentation

Good names make most review comments unnecessary. Before you open a PR, read your diff once only for names.

### Names

- **Say what it is in domain terms, not how or when it was made.** Use the vocabulary from the [glossary](./glossary.md);
  do not invent synonyms. Add a new term to the glossary in the same PR.
- **Avoid these patterns** (all taken from the current code base):

  | Pattern | Example | Better |
  | --- | --- | --- |
  | `_helper`, `_utils`, `do_`, `process_` with no object | `graph_creation_nodes_helper` | `add_nodes_to_graph` |
  | Version or step suffixes | `basic_node_breaker_network_powsybl_v2`, `preprocess_net_step1` | describe the content: `node_breaker_network_with_six_voltage_levels`, `clean_up_imported_network` |
  | One variable reused for different things | `res` holding flows, then masked flows, then monitored flows | `flows`, `masked_flows`, `monitored_flows` |
  | Generic containers | `df`, `data`, `tmp`, `result` | `branch_results`, `outage_group_table` |
  | Single letters outside formulas | `b = network.get_buses()` | `buses = network.get_buses()` |

- Single letters are fine for indices in short loops and for symbols from a formula the docstring cites.
- Keep the established conventions: `n_` prefix for counts and dimensions, `_mask` for boolean arrays, `_ids` for string identifiers,
  `from_node` / `to_node` for branch ends, `UPPER_SNAKE_CASE` for module constants.
- Booleans read as a statement: `is_monitored`, `has_converged`, `enable_bb_outages`.

### Type hints

- The package sources are type-checked with [ty](https://docs.astral.sh/ty/) as part of the pre-commit hooks
  (`uv run ty check`). `ty.toml` lists the checked sources.
- Where ty cannot infer a type, for example the result of a pandas, JAX or pypowsybl call, annotate the variable where
  it is defined (`limits: pd.DataFrame = ...`) instead of ignoring the diagnostic or weakening the return type.
- Annotated variables are checked at runtime by beartype in the tests, so the annotation has to be true.
- Return statements carry no `# ty: ignore` and no `cast`. If the returned value is untyped, annotate a local variable
  and return that; for dataframes with a schema, return the result of `Schema.validate(...)`.
- Keep a `# ty: ignore[<rule>]` for library limitations only, scoped to the rule and followed by the reason.

### Docstrings and comments

- Every public function has a NumPy-style docstring with `Parameters`, `Returns` and `Raises` where applicable
  (`ruff.toml`: `convention = "numpy"`). One-line docstrings are fine for small helpers without parameters.
- Document what the signature cannot say: intent, units (MW, p.u., degrees), array shapes, invariants, and why edge cases are handled
  the way they are. Do not restate the type hints.
- Dataclass and Pydantic attributes are documented with a string directly below the field.
- Comments explain *why*. If a comment explains *what* a block does, extract the block into a well-named function instead.
- When you change behaviour, update the docstring, the relevant `docs/` page, the [glossary](./glossary.md), and the
  [architecture model](https://github.com/eliagroup/ToOp/tree/main/docs/architecture) if cross-package flow changed.

## Release Process

Releases are managed through GitHub Actions. They create a Git tag and, for stable releases, a GitHub release and the documentation. No commits are created during the release process.

### Release Types

1. **Stable Releases** (from `main` branch):
   - Follow semantic versioning (e.g., `v1.2.3`)
   - Used for production-ready code
   - Get a GitHub release and documentation

2. **Development Releases** (from feature branches):
   - Include a development identifier (e.g., `v1.2.3.dev12345`)
   - Used for testing and preview purposes
   - Only get a Git tag

### Release Workflow

The release process is automated through `.github/workflows/release.yaml` and `.github/workflows/docs.yaml`:

1. **Manual Trigger**: Releases are triggered manually via GitHub Actions
2. **Version Calculation**: Commitizen analyzes commit history to determine the next version, or applies the bump type you selected. The version is shown in the run summary and in the name of the job waiting for approval, before anything is released
3. **Approval**: A reviewer approves the `release` environment, the only approval of a release
4. **Tag Creation**: A Git tag is created with the new version and pushed to the repository
5. **Draft Release** (stable releases only): A draft GitHub release is opened for the tag, with release notes generated from the merged pull requests. The summary of the run links to it
6. **Publishing** (stable releases only): You curate the notes and publish the draft by hand
7. **Documentation** (stable releases only): Publishing the release starts the `docs` workflow. It builds the documentation of the new release and deploys it to GitHub Pages as `latest`. The changelog page is built from the curated release notes

**Note**: No packages are published to external registries.

### Creating a Release

1. Ensure your branch has the changes you want to release
2. Go to the GitHub Actions tab in the repository
3. Select the "release" workflow
4. Click "Run workflow", select the appropriate branch and, if needed, a bump type (`auto`, `patch`, `minor` or `major`)
5. Check the version in the run summary or in the name of the waiting job, `Release v…`, then approve it. The workflow creates the tag and, on `main`, opens a draft GitHub release
6. For a stable release, curate the draft's notes, for example add an introduction or regroup the changes, and publish it. The docs are built without further approval

### Rebuilding the Documentation

To correct the changelog of a release later, edit its GitHub release notes first. Then select the "docs" workflow in the Actions tab, click "Run workflow" on `main` and enter the tag of the release, for example `v1.2.3`. Only that release's documentation is rebuilt. Leave the tag empty to rebuild the documentation of every stable release.

## Getting Help

If you have questions about contributing:

- Check existing issues and pull requests
- Review the codebase documentation in the `docs/` directory
- Reach out to the maintainers

Thank you for contributing to ToOp! 🚀

## License

When you contribute to ToOp, you acknowledge and agree to the terms set out for any current and future contributions you provide.

All contributions will be licensed according to the license specified in the repository.
