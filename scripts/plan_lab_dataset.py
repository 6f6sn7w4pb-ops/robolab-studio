"""Build a lab dataset plan (v2), audit it and print a summary; optionally save the plan document.

  plan_lab_dataset.py [--plan a0|lab_test|lab_2k|...] [--seed N] [--output PLAN.json]

The plan is pure data (no simulator): scenes, paired English instructions, splits, reserve scenes,
expected-failure controls and which cases the generic teacher will give a correction. An audit failure
(a held-out category, part type or phrasing in training, a repeated instance, unbalanced directions)
stops with an error. See docs/DATA_GENERATOR_DESIGN.md sections 6 and 7.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robolab.lab_dataset import LAB_PLANS, PLAN_COUNTS, plan_document  # noqa: E402
from robolab.lab_sampling import LAB_SCENE_SEED  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', choices=sorted(PLAN_COUNTS)+sorted(LAB_PLANS), default='a0')
    parser.add_argument('--seed', type=int, default=LAB_SCENE_SEED)
    parser.add_argument('--output', type=Path, help='write the plan document here (JSON)')
    args = parser.parse_args()
    document, cases, controls = plan_document(args.plan, args.seed)
    audit = document['audit']
    print(f"plan {args.plan}  seed {args.seed}  sha256 {document['plan_sha256']}")
    print(f"scenes {audit['scenes']}  cases {len(cases)} (planned and reserve)  controls {audit['controls']}")
    for split, row in audit['by_split'].items():
        if not (row['episodes'] or row['reserve_episodes']):
            continue
        print(f"  {split:14s} episodes {row['episodes']:4d}  reserve {row['reserve_episodes']:3d}  "
              f"held-out phrasing {row['held_out_phrasing']:3d}  obstacles 0/1/2 "
              f"{row['obstacles']['0']}/{row['obstacles']['1']}/{row['obstacles']['2']}  "
              f"corrections {row['corrections_planned']}")
        for key, sectors in row['direction_sectors'].items():
            print(f"      {key:22s} direction sectors {sectors}")
    examples = [case for case in cases if case.role == 'planned'][:2]
    examples += [case for case in cases if case.phrasing == 'held_out'][:2]+list(controls[:1])
    for case in examples:
        print(f"  e.g. {case.case_id}: {case.instruction_en}  ({case.split}, {case.expected})")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, sort_keys=True, indent=1, ensure_ascii=False)+'\n',
                               encoding='utf-8')
        print(f'wrote {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
