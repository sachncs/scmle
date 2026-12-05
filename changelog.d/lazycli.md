* **The command line imports only the module of the command it runs.**
  Importing `scmle.cli` used to import every command module, so
  `scmle serve` loaded 2,524 modules and reached 270 MiB resident before
  binding a socket, against 1,929 modules and 232 MiB for the serving code
  alone. That 38 MiB counted toward the C7 400 MiB objective. `scmle.cli`
  now lists its commands in `REGISTRY` as (name, module, class) and imports
  a command module on first use; `main` reads the command name past the
  global options (`cli.select`) and builds a parser with that command alone.
  `scmle --help`, a help option before the command and an unknown command
  still build the full parser. `cli.COMMANDS`, each command class
  (`cli.Serve`, `cli.Run`, ...) and each command module (`cli.delivery`)
  are still attributes of the package, made on first access.
  Breaking: those lazy names are no longer in `scmle.cli.__all__`, so
  `from scmle.cli import *` no longer brings them in; import them by name.
