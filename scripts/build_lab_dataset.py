"""Collect a lab dataset plan (v2) with the generic teacher, verify every episode by replay, index it.

  build_lab_dataset.py --output-dir DIR [--plan a0] [--seed N] [--workers 4] [--recheck 4]

Run it again on the same folder to resume: verified episodes are kept, interrupted ones are recorded again.
Rounds: the planned scenes first, then just enough reserve scenes, in plan order, for every group whose
scenes the teacher could not grasp (see robolab/lab_collection.py). Each worker owns one simulator.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MAX_ROUNDS = 10


def _setup():
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('DISPLAY', None)
    os.environ.pop('WAYLAND_DISPLAY', None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from robolab.config import LIBERO_ROOT
    sys.path.insert(0, str(LIBERO_ROOT))


def _worker(args):
    from robolab.lab_collection import run_worker

    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run_worker(args.output_dir.resolve(), args.only.split(','), stop=lambda: stopped,
               log=lambda line: print(line, flush=True))
    return 0


def _round(root, scene_ids, workers, number, stop_requested):
    shards = [scene_ids[k::workers] for k in range(workers) if scene_ids[k::workers]]
    processes = []
    for index, shard in enumerate(shards):
        log = (root/'logs'/f'round{number}_worker{index}.log').open('ab')
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--output-dir', str(root),
                   '--only', ','.join(shard)]
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
    while any(process.poll() is None for process, _ in processes):
        if stop_requested():
            for process, _ in processes:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
        time.sleep(5)
    for _, log in processes:
        log.close()
    return [process.returncode for process, _ in processes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plan', default='a0')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--recheck', type=int, default=4, help='member episodes recorded again from scratch and compared')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--only', default='', help=argparse.SUPPRESS)
    args = parser.parse_args()
    _setup()
    if args.worker:
        return _worker(args)
    from robolab.lab_collection import build_index, load_plan, pending_scenes, recheck_cases, recheck_choice, save_plan
    from robolab.lab_recording import publish_json
    from robolab.lab_sampling import LAB_SCENE_SEED

    if not 1 <= args.workers <= 8:
        parser.error('--workers must be 1-8')
    root = args.output_dir.resolve()
    save_plan(root, args.plan, LAB_SCENE_SEED if args.seed is None else args.seed)
    _, cases, controls = load_plan(root)
    stop = {'requested': False}

    def request_stop(*_):
        stop['requested'] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.monotonic()
    exit_codes = []
    for number in range(1, MAX_ROUNDS+1):
        pending, shortfall = pending_scenes(root, cases, controls)
        print(json.dumps(dict(event='round', round=number, scenes=len(pending), shortfall=shortfall)), flush=True)
        if not pending or stop['requested']:
            break
        exit_codes.append(_round(root, pending, args.workers, number, lambda: stop['requested']))
    recheck = None
    if not stop['requested'] and args.recheck > 0:
        from robolab.engine import Engine
        index = build_index(root)
        engine = Engine()
        try:
            recheck = recheck_cases(engine, root, recheck_choice(index, args.recheck),
                                    log=lambda line: print(line, flush=True))
        finally:
            engine.close()
    index = build_index(root, recheck=recheck, elapsed_wall_s=round(time.monotonic()-started, 1),
                        worker_exit_codes=exit_codes)
    publish_json(root/'result.json', index)
    print(json.dumps(dict(event='finished', passed=index['passed'], gate=index['gate'], totals=index['totals'],
                          shortfall=index['shortfall'])), flush=True)
    return 0 if index['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
