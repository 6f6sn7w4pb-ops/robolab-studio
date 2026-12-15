"""Phase A acceptance of the generic teacher on the parametric objects (design section 9: >= 90 % per part).

  evaluate_object_teacher.py --output-dir outputs/teacher_objects [--count 60] [--workers 4]
                             [--parts mug:handle,mug:body,mug:rim,tumbler:body,tumbler:rim]

Each (category, part) gets `count` scenes drawn like the dataset's (lab_sampling.sample_object_scene: a new
object, placement, 0-2 obstacles, start offset and turn, camera mounting errors) and the teacher runs through the
evaluation harness (300 ticks, metrics v3: the arm or hand touching a table or an obstacle fails the episode),
with its seeded corrections. Held-out parts (the rim) are evaluated too: the test sets need the teacher there.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GATE = .90
DEFAULT_PARTS = 'mug:handle,mug:body,mug:rim,tumbler:body,tumbler:rim'

_engine = None


def _setup():
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('DISPLAY', None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from robolab.config import LIBERO_ROOT
    sys.path.insert(0, str(LIBERO_ROOT))


@dataclass(frozen=True)
class ObjectCase:
    """What the evaluation harness reads from a case."""
    case_id: str
    scene: object
    part: str
    instruction_en: str
    split: str = 'check'

    def describe(self):
        return dict(case_id=self.case_id, split=self.split, category=self.scene.category, family=self.scene.family,
                    part=self.part, scene=asdict(self.scene),
                    instruction=dict(en=self.instruction_en, phrasing='seen', part_name=self.part))


MAX_DRAWS = 50


def draw_scene(category, part, index):
    """(key, scene) of one acceptance case. A block cluster carries only some kinds of pieces: while the object
    drawn lacks the part, draw again under key/1, key/2, ... (reproducible). Every other object has all its parts,
    so its key is the one earlier acceptance runs used."""
    from robolab.lab_sampling import sample_object_scene

    key = f'teacher/{category}/{part}/{index}'
    for attempt in range(MAX_DRAWS):
        drawn = key if attempt == 0 else f'{key}/{attempt}'
        scene = sample_object_scene(drawn, category, 'check')
        if part in {item.part_type for item in scene.part_table.parts if item.graspable}:
            return drawn, scene
    raise ValueError(f'no {category} with a {part} in {MAX_DRAWS} draws')


def run_case(task):
    category, part, index, out = task
    from robolab.grasp_teacher import GraspTeacherPolicy
    from robolab.p5_eval import run_eval_episode

    global _engine
    if _engine is None:
        from robolab.engine import Engine
        _engine = Engine()
    key, scene = draw_scene(category, part, index)
    noun = {'mug': 'mug', 'tumbler': 'cup'}.get(category, category.replace('_', ' '))
    case = ObjectCase(key.replace('/', '-'), scene, part, f'Grasp the {part} of the {noun} and lift it.')
    policy = GraspTeacherPolicy()
    directory = out/category/part/f'{index:03d}'
    result = run_eval_episode(_engine, case, policy, directory, keyframe_every=0, parts=scene.part_table)
    metrics, teacher = result['metrics'], result['policy']
    failure = teacher.get('planning_failure')
    plan = teacher.get('plan') or {}
    return dict(key=key, category=category, part=part, family=scene.family, obstacles=len(scene.obstacles),
                x_from_base_m=scene.x_from_base_m, y_m=scene.y_m, success=metrics['success'],
                refused=failure is not None, rejected=(failure or {}).get('rejected') or plan.get('rejected'),
                failure_reasons=metrics['failure_reasons'], arm_environment_ticks=metrics['arm_environment_ticks'],
                arm_contact_ticks=metrics['arm_contact_ticks'], correction=bool(plan.get('correction')
                                                                              and not plan['correction'].get('dropped')),
                chosen=(plan.get('candidate') or {}).get('closing'), plan_ticks=plan.get('ticks'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--count', type=int, default=60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--parts', default=DEFAULT_PARTS)
    args = parser.parse_args()
    _setup()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pairs = [tuple(item.split(':')) for item in args.parts.split(',') if item]
    tasks = [(category, part, index, out) for category, part in pairs for index in range(args.count)]
    started = time.monotonic()
    with ProcessPoolExecutor(max(1, min(args.workers, 8))) as pool:
        rows = list(pool.map(run_case, tasks))
    groups = {}
    for category, part in pairs:
        mine = [row for row in rows if (row['category'], row['part']) == (category, part)]
        reasons, rejected = {}, {}
        for row in mine:
            for reason in row['failure_reasons']:
                reasons[reason] = reasons.get(reason, 0)+1
            if row['refused']:
                for name, count in (row['rejected'] or {}).items():
                    rejected[name] = rejected.get(name, 0)+count
        success = sum(row['success'] for row in mine)
        groups[f'{category}:{part}'] = dict(
            episodes=len(mine), success=success, rate=round(success/len(mine), 4), passed=success/len(mine) >= GATE,
            refused=sum(row['refused'] for row in mine), failed=sum(not row['success'] and not row['refused'] for row in mine),
            arm_environment_episodes=sum(bool(row['arm_environment_ticks']) for row in mine),
            corrections=sum(row['correction'] for row in mine), failure_reasons=dict(sorted(reasons.items())),
            refusal_reasons=dict(sorted(rejected.items())))
    summary = dict(gate=GATE, passed=all(group['passed'] for group in groups.values()), groups=groups,
                   elapsed_s=round(time.monotonic()-started, 1))
    (out/'summary.json').write_text(json.dumps(dict(summary, episodes=rows), indent=1)+'\n')
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
