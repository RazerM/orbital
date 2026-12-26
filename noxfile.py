from collections.abc import Iterator
from contextlib import contextmanager

import nox

nox.needs_version = ">=2026.4.10"

nox.options.reuse_existing_virtualenvs = True
nox.options.default_venv_backend = "uv"

PYPROJECT = nox.project.load_toml("pyproject.toml")
PYTHON_VERSIONS = nox.project.python_versions(PYPROJECT)


@nox.session(python="3.13")
def docs(session: nox.Session) -> None:
    session.run_install("uv", "sync", "--no-default-groups", "--group=docs")

    temp_dir = session.create_tmp()
    session.run(
        "sphinx-build",
        "-W",
        "-b",
        "html",
        "-d",
        f"{temp_dir}/doctrees",
        "docs",
        "docs/_build/html",
        # Lets towncrier print any character in the changelog on Windows. This is
        # the default from Python 3.15.
        env={"PYTHONUTF8": "1"},
    )


@nox.session(python=PYTHON_VERSIONS)
def tests(session: nox.Session) -> None:
    session.run_install("uv", "sync", "--no-default-groups", "--group=test")

    session.run("pytest", *session.posargs)


@nox.session(name="test-min-deps", python=PYTHON_VERSIONS)
def test_min_deps(session: nox.Session) -> None:
    with restore_file("uv.lock"):
        session.run_install(
            "uv",
            "sync",
            "--no-default-groups",
            "--group=test",
            "--resolution=lowest-direct",
        )

        session.run("pytest", *session.posargs)


@nox.session(name="test-latest", python=PYTHON_VERSIONS)
def test_latest(session: nox.Session) -> None:
    session.run_install(
        "uv",
        "sync",
        "--no-default-groups",
        "--group=test",
        "--no-install-project",
    )
    session.run_install("uv", "pip", "install", "--upgrade", ".")

    session.run("pytest", *session.posargs)


@contextmanager
def restore_file(path: str) -> Iterator[None]:
    with open(path, "rb") as f:
        original = f.read()
    try:
        yield
    finally:
        with open(path, "wb") as f:
            f.write(original)
