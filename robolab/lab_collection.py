"""Collect a lab dataset plan with the v2 recorder: rounds, reserve replacement, replay checks, index
(phase A0-4b2).

Rules:
- A scene is usable when every case of it (the pair) is recorded, verified by replay byte for byte, and
  usable (the teacher did not refuse, succeeded, a grasp-stable tick exists, and the arm and hand never
  touched a table or an obstacle). One unusable case drops the whole scene, so pairs stay intact.
- Each group (see groups()) keeps its first usable scenes in plan order until it has as many as
  planned. Collection runs in rounds: the planned scenes first, then just enough reserve scenes in order.
  Whether a scene is usable does not depend on order or workers, so the selection is reproducible.
- Controls are recorded once; they are expected to fail (the teacher refuses to reach a blocked part).
- An interrupted episode folder moves to discarded/ and is recorded again.

Layout: plan.json, episodes/<case id>/ (with check.json), discarded/, recheck/, logs/, result.json.
"""
from collections import Counter
import json
from pathlib import Path
import shutil
import time

from .contact_store import canonical_json
from .lab_recording import COMPARED, MANIFEST_FILE, publish_json, sha256_file

INDEX_SCHEMA = 'robolab.lab_dataset_index.v2'
CHECK_FILE = 'check.json'
DIRECTORIES = ('episodes', 'discarded', 'recheck', 'logs')


def read_json(path):
    return json.loads(Path(path).read_bytes())


def load_plan(root):
    """The plan document and its cases, rebuilt from the saved name and seed and checked against the file."""
    from .lab_dataset import plan_document
    saved = read_json(Path(root)/'plan.json')
    document, cases, controls = plan_document(saved['plan'], saved['seed'])
    if document['plan_sha256'] != saved['plan_sha256']:
        raise ValueError('plan.json does not match the code that rebuilds it')
    return document, cases, controls


def groups(cases):
    """{group key: [(scene id, [cases]), ...]} in plan order, and the planned scene count per group. A group is
    the scene key without its index: category, the stepped bar's family, split and, in the phase A5 plans' test
    splits, phrasing (a mug's drawn handle family does not split its group)."""
    by_group, planned = {}, Counter()
    for case in cases:
        key = case.scene.scene_id.rsplit('/', 1)[0]
        scenes = by_group.setdefault(key, {})
        scenes.setdefault(case.scene.scene_id, []).append(case)
        if case.role == 'planned' and len(scenes[case.scene.scene_id]) == 1:
            planned[key] += 1
    ordered = {key: sorted(scenes.items(), key=lambda item: int(item[0].rsplit('/', 1)[1].split('.')[0]))
               for key, scenes in by_group.items()}
    return ordered, planned


def case_state(root, case):
    """'missing', 'usable' or 'unusable' from the episode's check file."""
    check = Path(root)/'episodes'/case.case_id/CHECK_FILE
    if not check.is_file():
        return 'missing'
    result = read_json(check)
    return 'usable' if result['status'] == 'verified' and result['usable'] else 'unusable'


def scene_state(root, scene_cases):
    states = {case_state(root, case) for case in scene_cases}
    if 'missing' in states:
        return 'missing'
    return 'usable' if states == {'usable'} else 'unusable'


def pending_scenes(root, cases, controls):
    """Scenes to record in the next round (scene ids, in plan order), and the shortfall per group."""
    ordered, planned = groups(cases)
    pending, shortfall = [], {}
    for key, scenes in ordered.items():
        usable, waiting = 0, []
        for scene_id, scene_cases in scenes:
            state = scene_state(root, scene_cases)
            if state == 'usable':
                usable += 1
            elif state == 'missing':
                waiting.append(scene_id)
            if usable+len(waiting) >= planned[key]:
                break
        pending += waiting
        if usable+len(waiting) < planned[key]:
            shortfall[key] = planned[key]-usable-len(waiting)
    pending += [control.scene.scene_id for control in controls if case_state(root, control) == 'missing']
    return pending, shortfall


def record_case(engine, root, case, log=print):
    """Record and replay-check one case; writes check.json last."""
    from .lab_recording import run_lab_episode, verify_lab_episode

    root = Path(root)
    directory = root/'episodes'/case.case_id
    if directory.exists():
        serial = sum(1 for _ in (root/'discarded').glob(case.case_id+'-*'))
        shutil.move(str(directory), root/'discarded'/f'{case.case_id}-{serial}')
    started = time.monotonic()
    check = dict(case_id=case.case_id, status='error', usable=False)
    try:
        manifest = run_lab_episode(engine, case, directory)
        recorded = time.monotonic()
        scratch = root/'discarded'/f'.replay-{case.case_id}'
        identical, differing = verify_lab_episode(engine, directory, scratch)
        shutil.rmtree(scratch, ignore_errors=True)
        check.update(status='verified' if identical else 'mismatch', identical=identical, differing=differing[:20],
                     usable=bool(identical and manifest['usable']), episode_status=manifest['status'],
                     success=manifest['metrics']['success'], ticks=manifest['ticks'],
                     record_wall_s=round(recorded-started, 3), verify_wall_s=round(time.monotonic()-recorded, 3),
                     manifest_sha256=sha256_file(directory/MANIFEST_FILE))
    except Exception as error:
        check.update(error=str(error)[:500])
        if not directory.exists():
            directory.mkdir(parents=True)
    publish_json(directory/CHECK_FILE, check)
    log(json.dumps(dict(event='episode', **{key: check.get(key) for key in
                                            ('case_id', 'status', 'usable', 'episode_status', 'ticks', 'record_wall_s',
                                             'verify_wall_s', 'error')})))
    return check


def run_worker(root, scene_ids, *, stop=lambda: False, log=print):
    from .engine import Engine

    _, cases, controls = load_plan(root)
    by_scene = {}
    for case in list(cases)+list(controls):
        by_scene.setdefault(case.scene.scene_id, []).append(case)
    engine = Engine()
    try:
        for scene_id in scene_ids:
            for case in by_scene[scene_id]:
                if stop():
                    log(json.dumps(dict(event='stopped', case_id=case.case_id)))
                    return
                if case_state(root, case) != 'missing':
                    continue
                record_case(engine, root, case, log)
    finally:
        engine.close()


def compare_recording(first, second):
    """Byte comparison of two recordings of one case (manifest, trace, frames, every image)."""
    first, second = Path(first), Path(second)
    differing = [name for name in (MANIFEST_FILE,)+COMPARED if sha256_file(first/name) != sha256_file(second/name)]
    images = sorted(path.name for path in (first/'rgb').iterdir())
    if images != sorted(path.name for path in (second/'rgb').iterdir()):
        differing.append('rgb/(file list)')
    else:
        differing += ['rgb/'+name for name in images if sha256_file(first/'rgb'/name) != sha256_file(second/'rgb'/name)]
    return dict(case_id=first.name, identical=not differing, differing=differing[:20], images_compared=len(images))


def members(root, cases):
    """Accepted cases per group: the first usable scenes in plan order, as many as planned."""
    ordered, planned = groups(cases)
    chosen, replaced = {}, {}
    for key, scenes in ordered.items():
        accepted, dropped = [], []
        for scene_id, scene_cases in scenes:
            if len(accepted) == planned[key]:
                break
            state = scene_state(root, scene_cases)
            if state == 'usable':
                accepted.append(scene_cases)
            elif state == 'unusable':
                dropped.append(scene_id)
        chosen[key] = [case for scene_cases in accepted for case in scene_cases]
        replaced[key] = dropped
    return chosen, replaced, planned


def build_index(root, *, recheck=None, elapsed_wall_s=None, worker_exit_codes=None):
    from .lab_dataset import sector

    root = Path(root)
    document, cases, controls = load_plan(root)
    chosen, replaced, planned = members(root, cases)
    rows = []
    for case in list(cases)+list(controls):
        directory = root/'episodes'/case.case_id
        check = read_json(directory/CHECK_FILE) if (directory/CHECK_FILE).is_file() else None
        manifest = read_json(directory/MANIFEST_FILE) if check and (directory/MANIFEST_FILE).is_file() else None
        episode_status = manifest['status'] if manifest else None
        if episode_status not in ('finalized', 'refused'):
            manifest = None                     # the recording stopped with an error: there is no outcome to read
        correction = (manifest['teacher'].get('plan') or {}).get('correction') if manifest else None
        rows.append(dict(case_id=case.case_id, split=case.split, role=case.role, expected=case.expected,
                         part=case.part, phrasing=case.phrasing, correction_planned=case.correction_planned,
                         status=check['status'] if check else 'missing', usable=bool(check and check['usable']),
                         episode_status=episode_status,
                         ticks=manifest['ticks'] if manifest else None,
                         stable_tick=manifest['stable_tick'] if manifest else None,
                         correction_ticks=manifest['correction_ticks'] if manifest else None,
                         correction_applied=bool(correction and correction.get('dropped') is None),
                         arm_contact_ticks=manifest['arm_contact_ticks'] if manifest else None,
                         arm_environment_ticks=manifest['arm_environment_ticks'] if manifest else None,
                         saturated_action_ticks=manifest['metrics']['saturated_action_ticks'] if manifest else None,
                         success=manifest['metrics']['success'] if manifest else None,
                         failure_reasons=manifest['metrics']['failure_reasons'] if manifest else None,
                         refusal=(manifest['teacher'].get('planning_failure') or {}).get('rejected') if manifest else None,
                         record_wall_s=check.get('record_wall_s') if check else None,
                         verify_wall_s=check.get('verify_wall_s') if check else None))
    member_ids = {case.case_id for group in chosen.values() for case in group}
    for row in rows:
        row['member'] = row['case_id'] in member_ids
    by_id = {case.case_id: case for case in cases}

    def stats(selected):
        ticks = sorted(row['ticks'] for row in selected)
        sectors = {}
        for row in selected:
            case = by_id[row['case_id']]
            sectors.setdefault(case.part, [0, 0, 0, 0])[sector(case.scene, case.part)] += 1
        return dict(episodes=len(selected), ticks=dict(min=ticks[0], median=ticks[len(ticks)//2], max=ticks[-1])
                    if ticks else None, corrections_applied=sum(row['correction_applied'] for row in selected),
                    held_out_phrasing=sum(row['phrasing'] == 'held_out' for row in selected),
                    obstacles={str(n): sum(len(by_id[row['case_id']].scene.obstacles) == n for row in selected)
                               for n in (0, 1, 2)},
                    arm_contact_episodes=sum(bool(row['arm_contact_ticks']) for row in selected),
                    saturated_action_episodes=sum(bool(row['saturated_action_ticks']) for row in selected),
                    direction_sectors=sectors)

    member_rows = [row for row in rows if row['member']]
    splits = sorted({row['split'] for row in member_rows})
    shortfall = {key: planned[key]-len({c.scene.scene_id for c in chosen[key]}) for key in planned
                 if len({c.scene.scene_id for c in chosen[key]}) < planned[key]}
    recorded = [row for row in rows if row['status'] != 'missing']
    control_rows = [row for row in rows if row['split'] == 'control']
    totals = dict(recorded=len(recorded), verified=sum(row['status'] == 'verified' for row in recorded),
                  mismatches=sum(row['status'] == 'mismatch' for row in recorded),
                  errors=sum(row['status'] == 'error' for row in recorded),
                  refused=sum(row['episode_status'] == 'refused' for row in recorded if row['split'] != 'control'),
                  failed=sum(row['episode_status'] == 'finalized' and not row['success'] for row in recorded),
                  members=len(member_rows))
    controls_ok = all(row['status'] == 'verified' and not row['success'] for row in control_rows)
    gate = dict(groups_filled=not shortfall, members_verified=all(row['status'] == 'verified' for row in member_rows),
                no_errors=totals['errors'] == 0 and totals['mismatches'] == 0, controls_fail_as_expected=controls_ok,
                recheck_identical=None if recheck is None else all(item['identical'] for item in recheck))
    passed = all(value is not False for value in gate.values()) and recheck is not None
    return dict(schema=INDEX_SCHEMA, plan=document['plan'], plan_sha256=document['plan_sha256'], passed=passed,
                gate=gate, totals=totals, shortfall=shortfall,
                groups={key: dict(planned=planned[key], accepted=len({c.scene.scene_id for c in chosen[key]}),
                                  replaced_scenes=replaced[key]) for key in planned},
                by_split={split: stats([row for row in member_rows if row['split'] == split]) for split in splits},
                members={split: [row['case_id'] for row in member_rows if row['split'] == split] for split in splits},
                controls=control_rows, recheck=recheck, elapsed_wall_s=elapsed_wall_s,
                worker_exit_codes=worker_exit_codes, cases=rows)


def recheck_choice(index, count):
    """Member cases to record again from scratch: the first of every split, the first corrected one, then
    members in index order until `count`."""
    picked = [ids[0] for ids in index['members'].values() if ids]
    corrected = [row['case_id'] for row in index['cases'] if row['member'] and row['correction_applied']]
    if corrected and corrected[0] not in picked:
        picked.append(corrected[0])
    for row in index['cases']:
        if len(picked) >= count:
            break
        if row['member'] and row['case_id'] not in picked:
            picked.append(row['case_id'])
    return picked[:count]


def recheck_cases(engine, root, case_ids, log=print):
    from .lab_recording import run_lab_episode

    root = Path(root)
    _, cases, controls = load_plan(root)
    by_id = {case.case_id: case for case in list(cases)+list(controls)}
    results = []
    for case_id in case_ids:
        target = root/'recheck'/case_id
        if target.exists():
            shutil.rmtree(target)
        run_lab_episode(engine, by_id[case_id], target)
        result = compare_recording(root/'episodes'/case_id, target)
        results.append(result)
        log(json.dumps(dict(event='recheck', **result)))
    return results


def save_plan(root, name, seed):
    from .lab_dataset import plan_document
    root = Path(root)
    for directory in DIRECTORIES:
        (root/directory).mkdir(parents=True, exist_ok=True)
    document, _, _ = plan_document(name, seed)
    path = root/'plan.json'
    if path.is_file():
        saved = read_json(path)
        if saved['plan_sha256'] != document['plan_sha256']:
            raise ValueError('a different plan already lives in this folder')
        return document
    path.write_bytes(canonical_json(document)+b'\n')
    return document

