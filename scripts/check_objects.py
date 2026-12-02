"""Phase A checks of the parametric objects: rest after the drop, and review renders.

  check_objects.py --category mug --count 200 --workers 4 --output-dir outputs/objects_check/mug \
                   [--sheet docs/figures/objects/mug.png] [--seed N]

Instance i is the object sampled for key '<category>/<i>', placed at a seeded position and yaw on the object
table (the scene sampler's range, no obstacles, nominal cameras) and left under the controller's hold command:
after 0.6 s it must move < 1 mm and turn < 1 degree over the next 0.6 s (design 3.2). The gate is >= 99 % at
rest. The first eight instances are also rendered close up, and the first four as the external camera sees
them (the dataset's 224 x 224 padded image); --sheet joins them into one review image.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GATE = .99
CLOSE_UPS = 8
CAMERA_VIEWS = 4
TILE = (360, 270)

_engine = None
_renderer = None


def _setup():
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('DISPLAY', None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from robolab.config import LIBERO_ROOT
    sys.path.insert(0, str(LIBERO_ROOT))


def _close_up(engine, yaw_deg):
    """Three-quarter view from the handle's left side, 30 cm away."""
    import mujoco
    from robolab.objects import OBJECT_BODY

    global _renderer
    if _renderer is None or _renderer[0] is not engine.model:       # a renderer belongs to one model
        _renderer = (engine.model, mujoco.Renderer(engine.model, TILE[1], TILE[0]))
    renderer = _renderer[1]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = engine.data.xpos[engine.model.body(OBJECT_BODY).id]+[0., 0., .045]
    camera.distance, camera.azimuth, camera.elevation = .30, yaw_deg+240., -25.
    renderer.update_scene(engine.data, camera)
    return renderer.render()


def check_instance(task):
    """Worker: install, rest check, optional renders. One simulator per process."""
    category, index, seed, out = task
    from PIL import Image
    from robolab.engine import Engine
    from robolab.lab_scene import LabObjectScene
    from robolab.objects import CATEGORY_CLASSES
    from robolab.objects.rest import rest_check, rest_placement
    from robolab.p5_variation import load_eval_scene

    global _engine
    if _engine is None:
        _engine = Engine()
    key = f'{category}/{index}'
    target = CATEGORY_CLASSES[category].sample(key, seed)
    x, y, yaw = rest_placement(key, seed)
    scene = LabObjectScene(f'{key}/rest', category, 'rest', 'check', target, x, y, yaw)
    osc, _ = load_eval_scene(_engine, scene)
    scene.part_table.check_model(_engine.model)
    body = _engine.model.body(scene.part_table.body).id
    row = dict(key=key, object=target.describe(), x_from_base_m=x, y_m=y, yaw_deg=yaw,
               mass_kg=round(float(_engine.model.body_subtreemass[body]), 4))
    result = rest_check(_engine, osc)
    row.update(move_mm=round(result['move_m']*1000, 4), turn_deg=round(result['turn_deg'], 4),
               sink_mm=round((scene.layout.object_table_height-result['settled_z_m'])*1000, 3), at_rest=result['at_rest'])
    if index < CLOSE_UPS:
        Image.fromarray(_close_up(_engine, yaw)).save(out/'close_up'/f'{index:03d}.png')
    if index < CAMERA_VIEWS:
        Image.fromarray(_engine.camera_rgb(_engine.data)['agentview']).save(out/'camera'/f'{index:03d}.png')
    return row


def sheet(out, category, rows, path):
    """Close-ups in two rows, then the camera views, each tile labelled with its size."""
    from PIL import Image, ImageDraw

    close = [Image.open(out/'close_up'/f'{i:03d}.png') for i in range(min(CLOSE_UPS, len(rows)))]
    camera = [Image.open(out/'camera'/f'{i:03d}.png').resize((TILE[1], TILE[1])) for i in range(min(CAMERA_VIEWS, len(rows)))]
    width = 4*TILE[0]
    canvas = Image.new('RGB', (width, 2*TILE[1]+TILE[1]), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, tile in enumerate(close):
        x, y = (i % 4)*TILE[0], (i//4)*TILE[1]
        canvas.paste(tile, (x, y))
        o = rows[i]['object']
        text = f"{rows[i]['key']}  D {o['outer_diameter_m']*100:.1f} cm  H {o['height_m']*100:.1f} cm"
        if 'handle_style' in o:
            text += f"  {o['handle_style']} handle"
        draw.text((x+6, y+6), text, fill='black')
    for i, tile in enumerate(camera):
        x = i*TILE[0]+(TILE[0]-TILE[1])//2
        canvas.paste(tile, (x, 2*TILE[1]))
        draw.text((x+6, 2*TILE[1]+6), f"{rows[i]['key']} external camera", fill='white')
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--category', required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sheet', type=Path)
    args = parser.parse_args()
    _setup()
    from robolab.objects import CATEGORY_CLASSES, OBJECT_SEED

    if args.category not in CATEGORY_CLASSES:
        parser.error('category must be one of '+', '.join(sorted(CATEGORY_CLASSES)))
    seed = OBJECT_SEED if args.seed is None else args.seed
    out = args.output_dir.resolve()
    for sub in ('close_up', 'camera'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tasks = [(args.category, index, seed, out) for index in range(args.count)]
    with ProcessPoolExecutor(max(1, min(args.workers, 8))) as pool:
        rows = list(pool.map(check_instance, tasks))
    at_rest = sum(row['at_rest'] for row in rows)
    masses = sorted(row['mass_kg'] for row in rows)
    summary = dict(category=args.category, seed=seed, count=len(rows), at_rest=at_rest, rate=at_rest/len(rows),
                   gate=GATE, passed=at_rest/len(rows) >= GATE, max_move_mm=max(row['move_mm'] for row in rows),
                   max_turn_deg=max(row['turn_deg'] for row in rows), max_sink_mm=max(row['sink_mm'] for row in rows),
                   mass_kg=dict(min=masses[0], median=masses[len(masses)//2], max=masses[-1]),
                   not_at_rest=[row['key'] for row in rows if not row['at_rest']],
                   elapsed_s=round(time.monotonic()-started, 1))
    (out/'result.json').write_text(json.dumps(dict(summary, instances=rows), indent=1)+'\n')
    if args.sheet:
        sheet(out, args.category, rows, args.sheet.resolve())
    print(json.dumps(summary), flush=True)
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
