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

4. **Implement and validate** (tests + checks):
   ```bash
   uv run pytest
   uv run prek run --all-files
   ```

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
   - Code coverage must be over 90% and aimed for 100%.
   - Test locally by running `uv run pytest`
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

## Release Process

Releases are managed through GitHub Actions. They create a Git tag and, for stable releases, a GitHub release and the documentation. No commits are created during the release process.

### Release Types

1. **Stable Releases** (from `main` branch):
   - Follow semantic versioning (e.g., `v1.2.3`)
   - Used for production-ready code
   - Get a GitHub release and new documentation

2. **Development Releases** (from feature branches):
   - Include a development identifier (e.g., `v1.2.3.dev12345`)
   - Used for testing and preview purposes
   - Only get a Git tag

### Release Workflow

The release process is automated through `.github/workflows/release.yaml`:

1. **Manual Trigger**: Releases are triggered manually via GitHub Actions
2. **Version Calculation**: Commitizen analyzes commit history to determine the next version
3. **Tag Creation**: A Git tag is created with the new version and pushed to the repository
4. **GitHub Release** (stable releases only): A GitHub release is published for the tag, with release notes generated from the merged pull requests
5. **Documentation** (stable releases only): After a reviewer approves the `docs` environment, the documentation is built for every published stable release and deployed to GitHub Pages. The new release becomes `latest`, and each release's changelog page is built from its GitHub release notes

The documentation is built in the same workflow run, after the GitHub release is published, so the new release is always part of it.

**Note**: No packages are published to external registries.

### Creating a Release

1. Ensure your branch has the changes you want to release
2. Go to the GitHub Actions tab in the repository
3. Select the "release" workflow
4. Click "Run workflow" and select the appropriate branch
5. The workflow will automatically determine the next version, create a tag and, on `main`, publish the GitHub release
6. For a stable release, edit the generated release notes if you want to add an introduction or regroup the changes. Then approve the `publish-docs` job. The changelog in the docs shows the notes as they are when the job runs

To rebuild the documentation without a new release, for example after fixing the notes of a release, re-run the `publish-docs` job of the latest stable release run.

## Getting Help

If you have questions about contributing:

- Check existing issues and pull requests
- Review the codebase documentation in the `docs/` directory
- Reach out to the maintainers

Thank you for contributing to ToOp! 🚀

## License

When you contribute to ToOp, you acknowledge and agree to the terms set out for any current and future contributions you provide.

All contributions will be licensed according to the license specified in the repository.
