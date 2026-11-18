{
  config,
  lib,
  defaultPackage,
  ...
}:

let
  cfg = config.programs.mico;
in
{
  options.programs.mico = {
    enable = lib.mkEnableOption "mico, a terminal coding agent";

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      defaultText = lib.literalExpression "mico.packages.<system>.default";
      description = "The mico package to install.";
    };

    settings = lib.mkOption {
      type = lib.types.attrsOf lib.types.attrs;
      default = { };
      description = "Contents of ~/.config/mico/config.json.";
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = [ cfg.package ];

    home.file.".config/mico/config.json" = lib.mkIf (cfg.settings != { }) {
      text = builtins.toJSON cfg.settings + "\n";
    };
  };
}
