<<<<<<< HEAD
"""Command-line entry point: run research experiments E1-E4 from a plan.
=======
"""Command-line entry point: run research experiments E1-E4 from plans.
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2

Examples:
    # Cadia, every stage in order
    python3 subsystems/map/run_experiments.py \
<<<<<<< HEAD
        --plan subsystems/map/experiments/cadia.yaml --stage e1 e2 e3 e4
=======
        --plan subsystems/map/experiments/cadia.yaml

    # One model of E1 only
    python3 subsystems/map/run_experiments.py \
        --plan subsystems/map/experiments/cadia.yaml --stage e1 --models trf

    # E4 at both sites, then the cross-site comparison (Fig. 8)
    python3 subsystems/map/run_experiments.py \
        --plan subsystems/map/experiments/cadia.yaml \
               subsystems/map/experiments/western_platinum.yaml \
        --stage e4 --e4-summary /path/to/e4_summary
>>>>>>> b3828fa28d79a7cfa55b729eea261d8106f3a6c2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from subsystems.map.pipelines.experiment_pipeline import (
    STAGES,
    load_plan,
    run_experiments,
    summarise_e4,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--plan', type=Path, nargs='+', required=True, help='experiment plan YAML(s)'
    )
    parser.add_argument(
        '--stage',
        nargs='+',
        choices=STAGES,
        default=list(STAGES),
        help='stages to run, in order (default: all)',
    )
    parser.add_argument(
        '--models', nargs='+', choices=('trf', 'lstm'), help='override plan models'
    )
    parser.add_argument(
        '--e4-summary',
        type=Path,
        help='write the cross-site E4 table and figure to this directory',
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s'
    )
    plans = [load_plan(path) for path in args.plan]
    for plan in plans:
        if args.models:
            plan['models'] = args.models
        run_experiments(plan, tuple(args.stage))
    if args.e4_summary:
        summarise_e4(plans, args.e4_summary)


if __name__ == '__main__':
    main()
