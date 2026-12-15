"""Print one tuned hyperparameter from cfg/hyperparameters.yaml.

The experiment code reads this file directly, so you do not need this helper to
run anything - it exists so the pipeline scripts can echo the values they are
about to use, and so you can inspect a cell without opening the YAML.

Usage:
    python scripts/_lookup_hp.py in_domain_har naive tdost_temporal aruba all-distilroberta-v1 bilstm lr
    python scripts/_lookup_hp.py layout_agnostic_har naive tdost_temporal aruba all-distilroberta-v1 bilstm wd
"""
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("PyYAML is required (see environment.yml)", file=sys.stderr)
    sys.exit(1)


def main():
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)

    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo / "cfg" / "hyperparameters.yaml").read_text())

    scope, method, *rest = sys.argv[1:]
    key = rest.pop()
    try:
        node = cfg[scope][method]
    except KeyError:
        print(f"no such scope/method: {scope}.{method}", file=sys.stderr)
        sys.exit(3)

    for step in rest:
        try:
            node = node[step]
        except (KeyError, TypeError):
            print(f"no entry '{step}' under {scope}.{method}", file=sys.stderr)
            sys.exit(3)

    try:
        print(node["best_params"][key])
    except KeyError:
        print(f"no hyperparameter '{key}' at that location", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
