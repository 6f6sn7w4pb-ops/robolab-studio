"""RoboLab training configs for openpi (pi0.5 LoRA), registered at run time; openpi's source is never edited.

openpi finds configs in openpi.training.config._CONFIGS_DICT (get_config). This script builds our TrainConfig,
adds it to that dict, then calls openpi's own scripts/compute_norm_stats.py main(config_name) and
scripts/train.py main(config). Run with openpi's interpreter, from any directory:

  deactivate 2>/dev/null; unset VIRTUAL_ENV
  export HF_LEROBOT_HOME=~/projects/robolab-studio/outputs/lerobot HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
  PY=~/projects/openpi/.venv/bin/python
  $PY scripts/openpi_robolab.py norm-stats
  $PY scripts/openpi_robolab.py train --batch-size 32 --steps 300 --exp-name probe_bs32 --measure outputs/openpi_probe/bs32.json \
      --decay-steps 30000 --log-interval 1
  $PY scripts/openpi_robolab.py norm-stats --repo-id robolab/lab_a0_train      # another dataset under $HF_LEROBOT_HOME
  $PY scripts/openpi_robolab.py train --repo-id robolab/lab_2k_train --batch-size 32 --steps 30000 --seed 42 \
      --exp-name m1_seed42                                                       # a formal run (LAB_MASTER_PLAN 14.2)
  $PY scripts/openpi_robolab.py train ... --exp-name m1_seed42 --resume          # continue it after an interruption

Paths: norm stats go to outputs/openpi_assets/<config>/<repo_id>, checkpoints to outputs/openpi_checkpoints/<config>/<exp>.
Both are under outputs/, which later becomes a link to the work disk. Weights for pi05_base are fetched by openpi's
weight loader into ~/.cache/openpi on first use.

Formal training (LAB_MASTER_PLAN 14.2): batch 32 for every compared model; --seed sets the initialization, the
training randomness and the data order (openpi's seed, default 42); the cosine learning-rate schedule warms up for
1,000 steps to 2.5e-5 and decays to 2.5e-6 over the whole run (decay steps = --steps unless --decay-steps is given;
openpi's default is a fixed 30,000); a checkpoint every --save-interval steps (1,000), of which openpi keeps the
latest plus every multiple of --keep-period (10,000; a trial whose validation curve picks the step count can keep
more, e.g. 2,000), and always the final step. An existing checkpoint directory needs --resume (continue from its
latest checkpoint) or --overwrite (start again); otherwise openpi refuses to start. Every run appends its settings,
code version and dataset to outputs/openpi_checkpoints/<config>/<exp>.runs.jsonl.

`train --measure FILE` records, in the same process: the time from start to the initialized train state, the first
step (dominated by XLA compilation), the time of every later step (each "Step N" line is printed after
jax.device_get, i.e. after the step finished; log_interval is 1), the losses, JAX memory_stats (peak_bytes_in_use)
after training, sampled GPU memory and utilization (nvidia-smi) and host RSS of this process plus its data-loader
children (psutil), and the checkpoint size.
"""
import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OPENPI_ROOT = Path(os.environ.get('OPENPI_ROOT', '~/projects/openpi')).expanduser().resolve()
if __name__ == '__main__':
    sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_OFFLINE', '1')      # the LeRobot dataset is local; never download it

REPO_ID = 'robolab/p4d_v1_train'
CONFIG_NAME = 'pi05_robolab_lora'
# One config per compared model (LAB_MASTER_PLAN 14.3); M2 and M3 append a per-frame field of the same LeRobot
# dataset to the action chunk (scripts/openpi_robolab_aux.py). Each config keeps its own norm stats and checkpoints.
MODELS = {'m1': (CONFIG_NAME, ()),
          'm2': ('pi05_robolab_lora_m2', ('expected_contact',)),
          'm3': ('pi05_robolab_lora_m3', ('part_center',))}
CONFIG_NAMES = {name: fields for name, fields in MODELS.values()}
WARMUP_STEPS = 1_000                       # openpi's CosineDecaySchedule default (warm up to 2.5e-5)
SAVE_INTERVAL = 1_000                      # openpi's default
KEEP_PERIOD = 10_000                       # 14.2 rule 5: 30,000 steps keep 10,000, 20,000 and the last step
BASE_WEIGHTS = 'gs://openpi-assets/checkpoints/pi05_base/params'
ASSETS_BASE = ROOT/'outputs'/'openpi_assets'
CHECKPOINT_BASE = ROOT/'outputs'/'openpi_checkpoints'


def make_config(*, batch_size=32, num_train_steps=300, exp_name='probe', repo_id=REPO_ID, name=CONFIG_NAME, seed=42,
                decay_steps=None, save_interval=SAVE_INTERVAL, keep_period=KEEP_PERIOD, log_interval=100,
                resume=False, overwrite=False):
    """pi0.5 LoRA, following openpi's pi0_libero_low_mem_finetune plus pi05_libero's model settings.

    The schedule decays over decay_steps (default: the whole run). It is only built when training starts, so the
    bridge can make this config with the defaults to serve a checkpoint (check the steps with schedule_steps).
    The config name chooses the model: M1 trains on the actions only, M2 and M3 also on their field (MODELS)."""
    from openpi.models import pi0_config
    from openpi.training import config as _config
    from openpi.training import optimizer as _optimizer
    from openpi.training import weight_loaders

    if name not in CONFIG_NAMES:
        raise SystemExit(f'unknown RoboLab config {name!r}; one of {sorted(CONFIG_NAMES)}')

    model = dict(pi05=True, action_horizon=10, discrete_state_input=False,
                 paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    return _config.TrainConfig(
        name=name,
        exp_name=exp_name,
        model=pi0_config.Pi0Config(**model),
        data=data_config(repo_id, CONFIG_NAMES[name]),
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE_WEIGHTS),
        freeze_filter=pi0_config.Pi0Config(**model).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=WARMUP_STEPS,
                                                   decay_steps=decay_steps or num_train_steps),
        seed=seed,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        log_interval=log_interval,
        save_interval=save_interval,           # train.py also saves the final step (num_train_steps - 1)
        keep_period=keep_period,               # None: keep only the latest checkpoint
        resume=resume,
        overwrite=overwrite,
        wandb_enabled=False,
        assets_base_dir=str(ASSETS_BASE),
        checkpoint_base_dir=str(CHECKPOINT_BASE),
    )


def data_config(repo_id, fields=()):
    """openpi's LIBERO data config; with fields, they also go through the repack stage and onto the actions.

    The fields are read as chunks like the actions (action_sequence_keys) and AppendToActions concatenates them after
    the 7 robot actions. Repack transforms only touch dataset samples, so inference is the same as for M1."""
    from openpi import transforms as _transforms
    from openpi.training import config as _config

    base = _config.DataConfig(prompt_from_task=True)
    if not fields:
        return _config.LeRobotLiberoDataConfig(repo_id=repo_id, base_config=base, extra_delta_transform=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from openpi_robolab_aux import AUX_FIELDS, AppendToActions

    unknown = set(fields)-set(AUX_FIELDS)
    if unknown:
        raise SystemExit(f'no auxiliary field {sorted(unknown)}; one of {sorted(AUX_FIELDS)}')

    @dataclasses.dataclass(frozen=True)
    class RoboLabAuxDataConfig(_config.LeRobotLiberoDataConfig):
        aux_fields: tuple = ()

        def create(self, assets_dirs, model_config):
            created = super().create(assets_dirs, model_config)
            mapping = {'observation/image': 'image', 'observation/wrist_image': 'wrist_image',
                       'observation/state': 'state', 'actions': 'actions', 'prompt': 'prompt',
                       **{field: field for field in self.aux_fields}}
            repack = _transforms.Group(inputs=[_transforms.RepackTransform(mapping), AppendToActions(self.aux_fields)])
            return dataclasses.replace(created, repack_transforms=repack,
                                       action_sequence_keys=('actions', *self.aux_fields))

    return RoboLabAuxDataConfig(repo_id=repo_id, base_config=base, extra_delta_transform=False,
                                aux_fields=tuple(fields))


def schedule_steps(steps, decay_steps=None, save_interval=SAVE_INTERVAL, keep_period=KEEP_PERIOD):
    """Checked (decay_steps, keep_period) for a run of `steps`; keep_period 0 means keep only the latest checkpoint.

    optax's warmup cosine schedule needs more decay steps than warm-up steps (it raises ValueError otherwise), and a
    keep period that is not a multiple of the save interval would keep checkpoints that are never written."""
    decay = decay_steps or steps
    if steps <= 0 or save_interval <= 0 or keep_period < 0:
        raise SystemExit('--steps and --save-interval must be positive and --keep-period not negative')
    if decay <= WARMUP_STEPS:
        raise SystemExit(f'the learning rate decays over {decay} steps, which must exceed the {WARMUP_STEPS} warm-up '
                         f'steps; for a short probe give --decay-steps 30000 (openpi\'s default)')
    if keep_period and keep_period % save_interval:
        raise SystemExit(f'--keep-period {keep_period} must be a multiple of --save-interval {save_interval}')
    return decay, keep_period or None


def register(config):
    from openpi.training import config as _config

    if config.name in _config._CONFIGS_DICT:
        raise SystemExit(f'{config.name} already exists in openpi; refusing to replace it')
    _config._CONFIGS_DICT[config.name] = config
    return config


def openpi_script(name):
    sys.path.insert(0, str(OPENPI_ROOT/'scripts'))
    import importlib

    return importlib.import_module(name)


def check_environment(repo_id=REPO_ID):
    home = os.environ.get('HF_LEROBOT_HOME')
    if not home:
        raise SystemExit('Set HF_LEROBOT_HOME (e.g. ~/projects/robolab-studio/outputs/lerobot), the same value used '
                         'by scripts/convert_p4_to_lerobot.py.')
    dataset = Path(home).expanduser()/repo_id
    if not (dataset/'meta'/'info.json').is_file():
        raise SystemExit(f'LeRobot dataset not found at {dataset}')
    return dataset


class Sampler(threading.Thread):
    """GPU memory/utilization (nvidia-smi) and host RSS of this process tree (psutil), every period seconds."""
    def __init__(self, period=.5):
        super().__init__(daemon=True)
        self.period, self.samples, self.stopped = period, [], threading.Event()

    def run(self):
        import psutil

        me = psutil.Process()
        while not self.stopped.is_set():
            try:
                gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0].split(',')
                rss = me.memory_info().rss
                for child in me.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                self.samples.append(dict(t=time.perf_counter(), gpu_mib=int(gpu[0]), gpu_util=int(gpu[1]),
                                         rss_gib=rss/2**30, host_used_gib=psutil.virtual_memory().used/2**30))
            except Exception:   # sampling must never break training
                pass
            self.stopped.wait(self.period)


class StepClock:
    """Wraps sys.stdout: timestamps every line and records the "Step N: k=v, ..." lines of train.py.

    Every complete line is flushed at once: redirected to a log file, stdout is block-buffered, and train.py's loss
    lines (one per log_interval steps) would otherwise reach the file hours later, or only when training ends."""
    def __init__(self, stream):
        self.stream, self.partial, self.steps = stream, '', []

    def write(self, text):
        self.partial += text
        complete = '\n' in self.partial
        while '\n' in self.partial:
            line, self.partial = self.partial.split('\n', 1)
            now = time.perf_counter()
            if line.startswith('Step '):
                head, _, rest = line.partition(':')
                values = {}
                for item in rest.split(','):
                    key, _, value = item.strip().partition('=')
                    try:
                        values[key] = float(value)
                    except ValueError:
                        pass
                self.steps.append(dict(t=now, step=int(head.split()[1]), **values))
            self.stream.write(f'[{time.strftime("%H:%M:%S")}] {line}\n')
        if complete:
            self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class LogMarks(logging.Handler):
    def __init__(self):
        super().__init__()
        self.marks = {}

    def emit(self, record):
        message = record.getMessage()
        for key in ('Initialized data loader', 'Initialized train state'):
            if message.startswith(key) and key not in self.marks:
                self.marks[key] = time.perf_counter()


def dir_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file()) if Path(path).exists() else 0


def step_seconds(steps):
    """Seconds per step between consecutive logged steps (log_interval may be more than 1)."""
    return [(b['t']-a['t'])/(b['step']-a['step']) for a, b in zip(steps, steps[1:]) if b['step'] > a['step']]


def code_version():
    def git(*args):
        result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    paths = (git('diff', '--name-only', 'HEAD') or '').splitlines()   # tracked files that differ from the commit
    # uncommitted files with their content hash, so a run made before a commit can be matched to it later
    return dict(commit=git('rev-parse', 'HEAD'),
                modified={path: file_sha256(ROOT/path) if (ROOT/path).is_file() else None for path in paths})


def file_sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append_run_record(config, record):
    path = Path(config.checkpoint_base_dir)/config.name/f'{config.exp_name}.runs.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **record))+'\n')
    return path


def norm_stats(args):
    check_environment(args.repo_id)
    config = register(make_config(repo_id=args.repo_id, name=MODELS[args.model][0]))
    openpi_script('compute_norm_stats').main(config.name)
    print(json.dumps(dict(event='norm_stats', path=str(Path(config.assets_dirs)/config.data.repo_id))), flush=True)


def train(args):
    decay, keep = schedule_steps(args.steps, args.decay_steps, args.save_interval, args.keep_period)
    dataset = check_environment(args.repo_id)
    config = register(make_config(batch_size=args.batch_size, num_train_steps=args.steps, exp_name=args.exp_name,
                                  repo_id=args.repo_id, name=MODELS[args.model][0], seed=args.seed, decay_steps=decay,
                                  save_interval=args.save_interval, keep_period=keep, log_interval=args.log_interval,
                                  resume=args.resume, overwrite=args.overwrite))
    norm = Path(config.assets_dirs)/config.data.repo_id/'norm_stats.json'
    if not norm.is_file():
        raise SystemExit(f'Run norm-stats first ({norm} is missing)')
    train_module = openpi_script('train')
    import jax

    schedule = config.lr_schedule
    record = append_run_record(config, dict(
        event='start', argv=sys.argv[1:], code=code_version(), dataset=str(dataset), repo_id=config.data.repo_id,
        model=args.model, aux_fields=list(CONFIG_NAMES[config.name]),
        norm_stats=str(norm), norm_stats_sha256=file_sha256(norm), batch_size=config.batch_size,
        num_train_steps=config.num_train_steps, seed=config.seed, warmup_steps=schedule.warmup_steps,
        peak_lr=schedule.peak_lr, decay_steps=schedule.decay_steps, decay_lr=schedule.decay_lr,
        save_interval=config.save_interval, keep_period=config.keep_period, resume=config.resume,
        overwrite=config.overwrite, checkpoint_dir=str(config.checkpoint_dir)))
    marks, sampler, clock = LogMarks(), Sampler(), StepClock(sys.stdout)
    logging.getLogger().addHandler(marks)
    sampler.start()
    started = time.perf_counter()
    sys.stdout = clock
    outcome = 'error'
    try:
        train_module.main(config)
        outcome = 'finished'
    finally:
        sys.stdout = clock.stream
        sampler.stopped.set()
        sampler.join()
        kept = sorted((p.name for p in Path(config.checkpoint_dir).iterdir() if p.is_dir()), key=lambda n: (len(n), n)) \
            if Path(config.checkpoint_dir).exists() else []
        append_run_record(config, dict(event=outcome, wall_s=round(time.perf_counter()-started, 1),
                                       last_logged_step=clock.steps[-1]['step'] if clock.steps else None,
                                       checkpoint_steps=kept))
    finished = time.perf_counter()
    stats = jax.devices()[0].memory_stats() or {}
    steps = clock.steps
    report = dict(config=config.name, exp_name=config.exp_name, batch_size=config.batch_size,
                  num_train_steps=config.num_train_steps, seed=config.seed, decay_steps=schedule.decay_steps,
                  log_interval=config.log_interval, run_record=str(record), dataset=str(dataset), norm_stats=str(norm),
                  env={key: os.environ.get(key) for key in ('HF_LEROBOT_HOME', 'XLA_PYTHON_CLIENT_PREALLOCATE',
                                                             'XLA_PYTHON_CLIENT_MEM_FRACTION')},
                  wall_s=round(finished-started, 1))
    if steps:
        state_ready = marks.marks.get('Initialized train state', started)
        durations = step_seconds(steps)
        steady = durations[10:] or durations
        report.update(
            setup_s=round(state_ready-started, 1),
            first_step_s=round(steps[0]['t']-state_ready, 1),
            step_s_median=round(statistics.median(steady), 4), step_s_mean=round(statistics.mean(steady), 4),
            step_s_p90=round(sorted(steady)[int(.9*(len(steady)-1))], 4),
            steps_logged=len(steps), loss_first=steps[0].get('loss'), loss_last=steps[-1].get('loss'),
            loss_first10_mean=statistics.mean(s['loss'] for s in steps[:10] if 'loss' in s),
            loss_last10_mean=statistics.mean(s['loss'] for s in steps[-10:] if 'loss' in s),
            losses=[round(s.get('loss', float('nan')), 5) for s in steps])
        window = [s for s in sampler.samples if steps[min(10, len(steps)-1)]['t'] <= s['t'] <= steps[-1]['t']]
    else:
        window = sampler.samples
    report.update(
        jax_peak_bytes_in_use_gib=round(stats.get('peak_bytes_in_use', 0)/2**30, 3),
        jax_bytes_limit_gib=round(stats.get('bytes_limit', 0)/2**30, 3),
        gpu_mib_max=max((s['gpu_mib'] for s in sampler.samples), default=None),
        gpu_util_training_mean=round(statistics.mean(s['gpu_util'] for s in window), 1) if window else None,
        gpu_util_training_median=statistics.median(s['gpu_util'] for s in window) if window else None,
        gpu_util_training_below_50pct=round(sum(s['gpu_util'] < 50 for s in window)/len(window), 3) if window else None,
        host_rss_gib_max=round(max((s['rss_gib'] for s in sampler.samples), default=0), 2),
        host_used_gib_max=round(max((s['host_used_gib'] for s in sampler.samples), default=0), 2),
        samples=len(sampler.samples),
        checkpoint_dir=str(config.checkpoint_dir), checkpoint_bytes=dir_bytes(config.checkpoint_dir),
        checkpoint_steps=sorted(p.name for p in Path(config.checkpoint_dir).iterdir() if p.is_dir())
        if Path(config.checkpoint_dir).exists() else [])
    if args.measure:
        out = Path(args.measure)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(report, gpu_samples=[{k: round(v, 3) for k, v in s.items()}
                                                            for s in sampler.samples]), indent=1)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'losses'}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    stats = sub.add_parser('norm-stats', help='compute normalization statistics with openpi for our dataset')
    cmd = sub.add_parser('train', help='LoRA training through openpi scripts/train.py main(config)')
    for command in (stats, cmd):
        command.add_argument('--repo-id', default=REPO_ID, help='LeRobot dataset under $HF_LEROBOT_HOME')
        command.add_argument('--model', choices=sorted(MODELS), default='m1',
                             help='m1: actions only; m2: plus the expected contact points; m3: plus the part centre')
    cmd.add_argument('--batch-size', type=int, required=True)
    cmd.add_argument('--steps', type=int, required=True)
    cmd.add_argument('--exp-name', required=True)
    cmd.add_argument('--seed', type=int, default=42, help='initialization, training randomness and data order')
    cmd.add_argument('--decay-steps', type=int, help='steps of the cosine decay (default: --steps)')
    cmd.add_argument('--save-interval', type=int, default=SAVE_INTERVAL, help='write a checkpoint every N steps')
    cmd.add_argument('--keep-period', type=int, default=KEEP_PERIOD,
                     help='keep checkpoints at multiples of N besides the latest (0: only the latest)')
    cmd.add_argument('--log-interval', type=int, default=100, help='print loss every N steps')
    start = cmd.add_mutually_exclusive_group()
    start.add_argument('--resume', action='store_true', help='continue from the latest checkpoint of --exp-name')
    start.add_argument('--overwrite', action='store_true', help='delete the checkpoints of --exp-name and start again')
    cmd.add_argument('--measure', help='write the measurement report (JSON) here')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    norm_stats(args) if args.command == 'norm-stats' else train(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
