{
  description = "mico — terminal coding agent for small local models";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
  };

  outputs =
    { self, nixpkgs }:

    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      lib = nixpkgs.lib;
      python = pkgs.python3.withPackages (ps: [ ps.requests ]);
      mico-dev = pkgs.writeShellScriptBin "mico" ''
        root="''${MICO_ROOT:-$PWD}"
        while [ "$root" != "/" ] && [ ! -f "$root/pyproject.toml" ]; do
          root="$(dirname "$root")"
        done
        export PYTHONPATH="$root/src''${PYTHONPATH:+:$PYTHONPATH}"
        exec ${python}/bin/python -m mico "$@"
      '';
      mcp-dev = name: module: pkgs.writeShellScriptBin name ''
        root="''${MICO_ROOT:-$PWD}"
        while [ "$root" != "/" ] && [ ! -f "$root/pyproject.toml" ]; do
          root="$(dirname "$root")"
        done
        if [ ! -f "$root/pyproject.toml" ]; then
          root="${self}"
        fi
        export PYTHONPATH="$root:$root/src''${PYTHONPATH:+:$PYTHONPATH}"
        exec ${python}/bin/python -m ${module} "$@"
      '';
      mico-mcp-system-dev = mcp-dev "mico-mcp-system" "mcp.mico_system";
      mico-mcp-project-dev = mcp-dev "mico-mcp-project" "mcp.mico_project";
      mico-mcp-notes-dev = mcp-dev "mico-mcp-notes" "mcp.mico_notes";
      mico = pkgs.python3Packages.buildPythonApplication {
        pname = "mico";
        version = "0.2.0";
        pyproject = true;
        src = self;
        build-system = with pkgs.python3Packages; [ setuptools ];
        dependencies = with pkgs.python3Packages; [ requests ];
        nativeCheckInputs = [ pkgs.git pkgs.ripgrep ] ++ (with pkgs.python3Packages; [ unittestCheckHook ]);
        unittestFlags = [
          "discover"
          "-s"
          "tests"
          "-v"
        ];
        doCheck = true;
        meta = {
          description = "Terminal coding agent for small local models";
          license = lib.licenses.mit;
          maintainers = [ ];
          mainProgram = "mico";
        };
      };
    in
    {
      packages.${system}.default = mico;
      apps.${system}.default = {
        type = "app";
        program = "${mico}/bin/mico";
      };
      homeManagerModules.default = import ./modules/home-manager.nix {
        inherit lib;
        defaultPackage = mico;
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          python
          pkgs.ripgrep
          mico-dev
          mico-mcp-system-dev
          mico-mcp-project-dev
          mico-mcp-notes-dev
        ];

        shellHook = ''
          export MICO_ROOT="''${MICO_ROOT:-$PWD}"
          export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
        '';
      };
    };
}
