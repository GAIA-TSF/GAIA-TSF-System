"""Command-line entry point: run research experiments E1-E4 from a plan.

Example:
    python3 subsystems/map/run_experiments.py \
        --plan subsystems/map/experiments/cadia.yaml --stage e1 e2 e3 e4
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from subsystems.map.pipelines.experiment_pipeline import (
    STAGES,
    load_plan,
    run_experiments,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--plan', type=Path, required=True, help='experiment plan YAML')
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
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s'
    )
    plan = load_plan(args.plan)
    if args.models:
        plan['models'] = args.models
    run_experiments(plan, tuple(args.stage))


if __name__ == '__main__':
    main()
