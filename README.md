# ivy-lsp

Language Server Protocol (LSP) implementation for the [Ivy](https://github.com/kenmcmil/ivy) formal specification language. It is part of [PANTHER](https://github.com/ElNiak/PANTHER) and uses the parser and compiler of its Ivy fork, [PANTHER-Ivy](https://github.com/ElNiak/PANTHER-Ivy).

## Features

- **Document Symbols** -- outline view of types, objects, actions, modules, properties
- **Workspace Symbols** -- search symbols across all `.ivy` files
- **Go-to-Definition** -- jump to symbol definitions across `include` boundaries
- **Find References** -- locate all usages of a symbol in the workspace
- **Completion** -- context-aware suggestions (after `.`, `include`, keywords, symbols in scope)
- **Hover** -- type signatures and symbol details on mouse hover
- **Diagnostics** -- parse errors, missing `#lang` directive, unresolved includes, unmatched braces

## Installation

Native Windows is not supported in this version: the server does not start there, because it needs Python's `fcntl` and `resource` modules. The Windows Subsystem for Linux (WSL) should work as Linux does; it is not tested. On a disk that shows every folder as open to all users, as a Windows disk can under WSL, name the workspace in `IVY_WORKSPACE_ROOT` or `--workspace`: a folder that is open to all is not used when the engine finds it by itself, but the one that you name is, and so is PANTHER's folder above it. On every computer: below another user's folder in a folder that is open to all, the engine uses no marker of a workspace root and does not run PANTHER from there, also when you name the workspace. A real folder that root owns counts like your own.

```bash
pip install ivy-lsp
```

Or as an optional extra of `panther_ms_ivy`:

```bash
pip install panther_ms_ivy[lsp]
```

The packages on PyPI can be older than this page. A clone of [PANTHER-Ivy](https://github.com/ElNiak/PANTHER-Ivy) with its submodules holds both `panther_ms_ivy` and `ivy-lsp`. The installation from it needs Python 3.11 or later. It compiles a C library, so it also needs CMake, make, a C compiler, pkg-config and the development files of OpenSSL:

```bash
git clone --recurse-submodules https://github.com/ElNiak/PANTHER-Ivy.git
cd PANTHER-Ivy
export CMAKE_POLICY_VERSION_MINIMUM=3.5  # needed with CMake 4 or later
pip install . ./submodules/ivy-lsp
```

`pip install ivy-lsp` gives the editor's server and the index commands. The MCP tools need `pip install "ivy-lsp[mcp]"`, or `"./submodules/ivy-lsp[mcp]"` from a clone.

## Usage

Start the language server over stdio:

```bash
ivy_lsp
```

Or with the Python that has it installed:

```bash
python -P -m ivy_lsp
```

`-P` keeps Python from loading modules of the folder that you are in; see [Workspaces from others](#workspaces-from-others).

### With VS Code

Install the [Ivy Language](https://github.com/ElNiak/vscode-ivy#installation) extension, which automatically starts `ivy-lsp` for `.ivy` files.

### With Serena

Add `ivy` to the `languages` list in `.serena/project.yml`:

```yaml
languages:
  - python
  - ivy
```

## Configuration

When running standalone (outside VS Code), configure via environment variables:

**Workspace indexing:**

| Variable | Description |
|----------|-------------|
| `IVY_LSP_INCLUDE_PATHS` | Comma-separated directories to include (whitelist). When set, only these directories are scanned. |
| `IVY_LSP_EXCLUDE_PATHS` | Comma-separated folders to exclude, relative to the workspace root, beside the hardcoded exclusion list. Read only where no `.ivyworkspace` marker excludes a folder, and never by an index build. |

**Tool timeouts:**

| Variable | Default | Description |
|----------|---------|-------------|
| `IVY_LSP_VERIFY_TIMEOUT` | 120 | Timeout in seconds for `ivy_check` verification |
| `IVY_LSP_TOOL_COMPILE_TIMEOUT` | 300 | Timeout in seconds for `ivyc` compilation |
| `IVY_LSP_SHOW_MODEL_TIMEOUT` | 30 | Timeout in seconds for `ivy_show` model inspection |

**Diagnostics:**

| Variable | Default | Description |
|----------|---------|-------------|
| `IVY_LSP_DIAGNOSTIC_MODE` | strict | Which diagnostics the editor is shown: `strict` all, `standard` all but hints, `basic` errors only. It does not filter the `ivy_diagnostics` tool, which can list a problem the editor does not show. |

When using the [VS Code extension](https://github.com/ElNiak/vscode-ivy), indexing paths are set automatically from the `ivy.lsp.includePaths` and `ivy.lsp.excludePaths` settings.

Standalone example:

```bash
IVY_LSP_EXCLUDE_PATHS=submodules,test ivy_lsp
```

A `.ivy-lsp.yaml` in the workspace can hold settings too, but it names no place that the engine writes to or takes its own files from, because the file comes with the workspace. `cache_dir`, `runtime_dir`, `debug_log_path`, `observability_dir`, `rfc_cache_dir` and `rfc_local_dir` are refused there, with a warning that names the environment variable to use.

## Workspaces from others

The engine treats a cloned workspace as written by someone else. No record in it makes the engine copy a private file from outside the workspace. No setting, no record and no link that the repository holds chooses a place outside it that the engine writes to. No Python file in it is run when you open, check or compile a model. Some things stay with you:

- Start the engine with the installed command `ivy_lsp`, or with `python -P -m ivy_lsp`. Without `-P`, Python looks for the package `ivy_lsp` in the current folder first, so a workspace could bring its own.
- Compile a model, and test with it, only when you trust the workspace: a model can hold C++ code of its own, and `ivy_iut_test` runs the program `.venv/bin/panther` that it finds in the workspace or above it.
- A repository can hold a link in place of a protocol's folder that leads out of the workspace. The engine stores nothing behind such a link, and takes no record from there. Models, requirement manifests and the protocol's `.ivyworkspace` marker behind it are still read, as is a model file that is itself a link. Names and texts from there can then stand in the index and in replies.
- A dossier of `ivy_workflow_state` holds the text of every file its records name, and that can be any file in the workspace except those below `.git`. Read it before you share it.
- A workspace that you receive together with its `.git` folder, as in an archive, is trusted as git trusts it. The settings in that folder can name programs that git runs. A clone brings no such settings along.

On a computer that you share with other users, set `IVY_LSP_RUNTIME_DIR` to a folder that only you can open. The files by which the parts of the engine find each other are in `/tmp` otherwise. The folder has to exist.

## Requirements

- macOS or Linux; native Windows is not supported (see [Installation](#installation))
- Python 3.11+ (the engine exits at start on an older Python, naming the floor and the interpreter it found)
- `panther_ms_ivy` (Ivy parser and compiler, from [PANTHER-Ivy](https://github.com/ElNiak/PANTHER-Ivy))
- `pygls` (Python LSP framework)

## Development

```bash
git clone https://github.com/ElNiak/ivy-lsp.git
cd ivy-lsp
pip install -e ".[dev,mcp]"
IVY_CORPUS_ABSENT=1 IVY_PLUGIN_ABSENT=1 pytest tests/ -v
```

The two variables state that the protocol corpus and the plugin are not there. Leave
out `IVY_CORPUS_ABSENT` when this folder is the `ivy-lsp` submodule of a `panther_ivy`
checkout and `ivy` is installed from that checkout, and `IVY_PLUGIN_ABSENT` when
`panther-ivy-plugin` is checked out beside this folder.

### The commit guard (maintainers only)

The commit guard lets a branch move only to content that has passed the full tests. It
is off in a fresh clone. Once it is on, a commit, a fast-forward or any other move of the
branch to untested content is refused at once, and the refusal shows the one command to
run. No commit ever runs the tests itself.

```bash
.githooks/commit_guard.py group -- <paths>   # HEAD plus these files: what git commit -- <paths> commits
.githooks/commit_guard.py group              # what is staged
.githooks/commit_guard.py group <commit>     # a commit, and those between the branch and it
```

`group` changes neither your files nor what is staged. It works in one temporary folder,
in throwaway clones that share this repository's objects, and makes no git worktree. At
the end it removes that folder with all that is in it, and it never deletes anything
else. Each commit keeps a checkout of about 15 MB there until then. Stop a run with Ctrl-C
or a plain `kill`: one that was killed with `kill -9` leaves its folder in `$TMPDIR`,
where the system sweeps it, and its tests run on to their end. The settings come from the
content under test, so `group` starts the commands that this content names, as its own
tests could anyway. It needs a full clone: git shares no objects of a shallow one.

Each commit gets the format checks, the rule tests and its changed test files; the full
tests then run once, on the last content. The git hooks ask for both: the last content
must have passed the full tests, and each new commit on the branch's own line its checks
(a full run on its content counts for those too). What passed is written down under
`commit-guard/` in the repository's git folder at once, so a run that was stopped goes on
where it was. A group of many commits takes a minute or more for each: start it in the
background. If the branch moves in the meantime, run `group` once more, after a rebase
when you named a commit.

**Build the environments** once, in the main checkout. Linked worktrees use the same two.
`group` compares them with the pins in `pyproject.toml` and shows what to run when one is
missing or differs. A `uv venv` line does nothing where the folder is there already,
because `uv venv` could empty it: move a folder away whose Python no longer works.
`../..` is the `panther_ivy` checkout.

```bash
test ! -e .venv-guard && uv venv --python 3.11 --no-python-downloads .venv-guard
uv pip install --python .venv-guard/bin/python --group guard
test ! -e .venv-3.11 && uv venv --python 3.11 --no-python-downloads .venv-3.11
uv pip install --python .venv-3.11/bin/python --group suite -e '.[mcp]' -e ../..
```

**Switch it on** in the main checkout, on the branch to guard. First give the present
tip its receipt: run `.githooks/commit_guard.py group HEAD`, or, after a full run that
passed, `.githooks/commit_guard.py receipt <its --junitxml report>`. That command cannot
tell which content a report is from: give it only the report of a full run on this very
commit.

```bash
git config commitguard.branch "$(git branch --show-current)"
git config core.hooksPath "$(git rev-parse --show-toplevel)/.githooks"
```

The path must be absolute: with a relative one, a git command run from another folder or
from a linked worktree without `.githooks/` moves the branch unseen. The guard needs the
folder there: while the main checkout is on a branch without `.githooks/`, nothing is
guarded. git also no longer runs the git hooks in `.git/hooks`, those of
`pre-commit install` among them.

**After a refusal**, the text names the command that finishes a commit, a fast-forward,
or a merge, cherry-pick, revert or rebase under way. The commands it shows work from any
folder. For any other git command, `git status` says where it stands. A refused
`git rebase --apply` is finished, once `group` has passed, with
`git rebase --quit && git switch -C <branch>`: git has made the new commits by then, and
only the branch still has to move to them. When you give the refused command up instead,
its changes are still there. Run `group` before `git merge --ff-only`, and it does not
come to this. If a fast-forward was refused and you do not want it any more,
`git read-tree -m -u <refused commit> HEAD` takes its files back and keeps other edits.
Use that for a refused fast-forward only: after a refused commit it would delete your
change. A refused rename of the branch leaves the branch's reflog in
`logs/refs/.tmp-renamed-log` of the git folder; move it back to
`logs/refs/heads/<branch>`.

**Switch it off** with `git config --unset commitguard.branch` and
`git config --unset core.hooksPath`. Whoever may write to the repository can go past the
guard (`git -c core.hooksPath=/dev/null …`): it stops mistakes, not intent. A branch that
is guarded cannot be deleted or renamed either; moving it back to an older commit of its
own, or giving the last commit a new message, needs no run. Rewording older commits, or
going forward again over several, asks for the checks of those that have none. Turning
the branch into an alias of another one (`git symbolic-ref`) is refused where git tells
its hook about it. git does so since 2.46.0; an older one makes the alias without a word
to the hook, because such a change was no part of a reference transaction before.

`.githooks/commit_guard.json` lists the checks. A new test that reads every source file
belongs under `rule_tests` there; a test says so when it finds one that is missing.
Under `needs` it can name what the tests take from your machine: each `try` is a shell
command, and `group` prints the `otherwise` text before the run when that command fails.
`commit_guard.py` is the same file in `panther-ivy-plugin`: change both.

## License

MIT
