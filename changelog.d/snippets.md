* **The C12 snippet check builds every page on the measuring interpreter, and records a block the machine cannot run as not run.**
  The C12 run of 2026-12 failed snippets because of the harness's own
  environment, not the docs. Without `--python`, `uv venv` picked an x86_64
  CPython 3.14.8 that uv also manages on the arm64 machine, though the
  measuring interpreter is free-threaded CPython 3.14.7 for arm64. So
  LightGBM could not load the arm64 `libomp` (README.md:49), uv resolved
  `ray` for `macosx_26_0_x86_64` (docs/RELEASING.md:26, releasing.astro:25),
  and no `torch` or `onnxruntime` wheel existed for that interpreter. A page
  whose install failed then failed every later block, because a failed pip
  install installs nothing; that is why `numpy` and `sklearn` were missing
  on modeling.astro.
  `terminal.install` now passes `--python sys.executable`. `terminal.pythons`
  points `UV_PYTHON_INSTALL_DIR` at a folder that holds only the measuring
  interpreter, so a page's own `uv venv`, `uv sync --python 3.14` or
  `uv run` cannot reach another architecture either. The machine's
  managed-Python folder is no longer passed as a cache.
  A new module, `availability`, marks a block `skipped` (`not run: <reason>`)
  when it fails for what the machine lacks. That covers a tool of
  `availability.ENGINES`, such as docker, that is not on the page's `PATH`
  or not running; a dependency the package declares that has no wheel for
  the measuring interpreter and platform; and a later block's import of
  what that failed install would have brought. A requirement the page
  names itself, an install that could not reach its index, and a missing
  `scmle` module all stay `failed`. A skip still counts against the clause,
  as `docs/preregistration/c12.md` requires. The result's definition now
  names the interpreter.
