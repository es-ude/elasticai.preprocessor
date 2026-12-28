{
  pkgs,
  lib,
  config,
  inputs,
  ...
}: let
  pkgs-unstable = import inputs.nixpkgs-unstable {system = pkgs.stdenv.system;};
in {
  packages = [
    pkgs.git
    pkgs.tombi
    pkgs.ruff
    pkgs.gcc
    pkgs.iverilog
    pkgs.zlib # needed as dependency of cocotb under circumstances
    pkgs.alejandra # nix formatter
  ];
  cachix.enable = false;

  env.UV_PROJECT_ENVIRONMENT = lib.mkForce "${config.devenv.root}/.venv";
  enterShell = ''
    if [ -f "$DEVENV_ROOT/.venv/bin/activate" ]; then
      source "$DEVENV_ROOT/.venv/bin/activate"
    fi
  '';

  languages = {
    c = {
      enable = false;
    };
    nix = {
      enable = true;
    };
    python = {
      enable = true;
      version = "3.13";
      uv = {
        enable = true;
        package = pkgs-unstable.uv;
      };
    };
  };

  scripts = let
    uv_run = "${pkgs-unstable.uv}/bin/uv run";
    alej_run = "${pkgs.alejandra}/bin/alejandra";
    tombi_run = "${pkgs.tombi}/bin/tombi";
  in {
    run_tests_all = {
      exec = ''
        devenv tasks run test:all
      '';
    };
    run_tests_local = {
      exec = ''
        devenv tasks run check:local
      '';
    };
    run_tests_hardware = {
      exec = ''
        devenv tasks run test:hardware
      '';
    };
    fix_linting = {
      exec = ''
        ${uv_run} ruff format
        ${uv_run} ruff check --fix
        ${alej_run} --exclude ./.devenv --exclude ./.devenv.flake.nix .
        ${tombi_run} format
      '';
    };
  };

  tasks = let
    uv_run = "${pkgs-unstable.uv}/bin/uv run --active";
    uv_build = "${pkgs-unstable.uv}/bin/uv build";
  in {
    "project:sync" = {
      exec = ''
        ${uv_run} sync
      '';
    };
    "package:build" = {
      exec = ''
        ${uv_build}
      '';
    };
    "docs:check" = {
      exec = ''
        export LC_ALL=C  # necessary to run in github action
        ${uv_run} sphinx-build -b singlehtml docs build/docs
      '';
      after = ["docs:clean"];
    };
    "docs:build" = {
      exec = ''
        export LC_ALL=C  # necessary to run in github action
        ${uv_run} sphinx-build -j auto -b html docs build/docs
        touch build/docs/.nojekyll  # prevent github from trying to build the docs
      '';
      after = ["docs:clean"];
    };
    "docs:clean" = {
      exec = ''
        rm -rf build/docs/*
      '';
      before = ["docs:build"];
    };
    "test:fast" = {
      exec = ''
        ${uv_run} pytest -m 'not (simulation or hardware)' --reruns 5
      '';
      after = [
        "check:python-lint"
        "check:python-types"
        "check:toml-lint"
      ];
    };
    "test:simulation" = {
      exec = ''
        ${uv_run} pytest -m 'simulation' --reruns 2 -n auto
      '';
      after = ["test:fast"];
    };
    "test:hardware" = {
      exec = ''
        ${uv_run} --group hardware pytest -m 'hardware'
      '';
    };
    "test:all" = {
      exec = ''
        ${uv_run} pytest --reruns 5
      '';
    };
    "check:toml-lint" = {
      exec = ''
        ${uv_run} tombi check .
      '';
    };
    "check:python-lint" = {
      exec = ''
        ${uv_run} ruff check .
      '';
    };
    "check:python-types" = {
      exec = ''
        ${uv_run} ty check .
      '';
    };
    "check:dependencies" = {
      exec = ''
        ${uv_run} pip-audit
      '';
    };
    # Order: all checks (parallel), then the tests one after the other
    "check:local" = {
      after = ["test:simulation"];
    };
  };
}
