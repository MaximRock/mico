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
      mico = pkgs.python3Packages.buildPythonApplication {
        pname = "mico";
        version = "0.1.0";
        pyproject = true;
        src = self;
        build-system = with pkgs.python3Packages; [ setuptools ];
        dependencies = with pkgs.python3Packages; [ requests ];
        nativeCheckInputs = [ pkgs.ripgrep ] ++ (with pkgs.python3Packages; [ unittestCheckHook ]);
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
          (pkgs.python3.withPackages (ps: [ ps.requests ]))
          pkgs.ripgrep
        ];

        shellHook = ''
          export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
        '';
      };
    };
}
