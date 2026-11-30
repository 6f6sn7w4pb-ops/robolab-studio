"""Orthographic views of the wrist D455 on the real Franka Hand, plus the hand housing's outline.

  .venv-sim/bin/python scripts/wrist_mount_drawing.py --output-dir DIR [--offset-mm 65 --height-mm 10]

Writes DIR/wrist_mount_views.png (side and top views) and DIR/wrist_mount_geometry.json: the housing's
bounding box and its x/y extent in 5 mm slices along the hand axis, the bounding boxes of link7 and the
open fingers, the D455 body corners, and the nearest housing vertex to the body. Everything is in the
Franka Hand frame H of scripts/wrist_mount_spec.py, in millimetres, with the real hand's geometry: the
fingers 6.0 mm further from the flange than robosuite's, the housing and link7 unchanged, the camera at
wrist_mount_spec.py's real position. Meshes come from the robosuite model the studies use. The labels are
laid out for the recommended mount (65 mm, 10 mm); other mounts draw correctly but labels may overlap.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'scripts')]

import numpy as np  # noqa: E402

import study_wrist_camera as study  # noqa: E402
import wrist_mount_spec as wms  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--offset-mm', type=float, default=65.)
parser.add_argument('--height-mm', type=float, default=10., help='lens z in the simulated hand frame')
args = parser.parse_args()
out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
study._setup()
import mujoco  # noqa: E402
from robolab.engine import Engine  # noqa: E402
from robolab.lab_scene import HAND_BODY  # noqa: E402

engine = Engine()
engine.load_task(seed=0, init_index=0)
model, data = engine.model, engine.data


def geoms_in_hand(bodies):
    """[(geom name, vertices in H (mm), faces)] for mesh/box geoms of the given bodies."""
    hand = model.body(HAND_BODY).id
    position, rotation = data.xpos[hand], data.xmat[hand].reshape(3, 3)
    ids = {model.body(name).id for name in bodies}
    found = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in ids:
            mesh = study.geom_mesh(model, data, g)
            if mesh is not None:
                found.append((model.geom(g).name, (mesh[0]-position)@rotation*1000, mesh[1]))
    return found


finger_joints = [model.joint(f'gripper0_finger_joint{i}') for i in (1, 2)]
FINGER_BODIES = ('gripper0_leftfinger', 'gripper0_rightfinger', 'gripper0_finger_joint1_tip', 'gripper0_finger_joint2_tip')


def fingers(q):
    data.qpos[finger_joints[0].qposadr[0]], data.qpos[finger_joints[1].qposadr[0]] = q, -q
    mujoco.mj_forward(model, data)
    return geoms_in_hand(FINGER_BODIES)


fingers_open, fingers_closed = fingers(.04), fingers(0.)
housing_all = geoms_in_hand(('gripper0_right_gripper',))
link7 = geoms_in_hand(('robot0_link7',))
engine.close()
print('外壳上的几何体:', [(name, len(v)) for name, v, _ in housing_all], flush=True)
visual = [(n, v, f) for n, v, f in housing_all if 'visual' in n] or housing_all
hv = np.concatenate([v for _, v, _ in visual])

SHIFT = wms.REAL_SHIFT_MM
spec = wms.spec(args.offset_mm, args.height_mm)
lens = np.array(spec['lens_real']['H'])
corners = np.array(spec['body']['corners_real_H'])
tcp_real = np.array([0., 0., wms.SIM_TCP_MM+SHIFT])

# 外壳外形：包围盒 + 每 5 mm 一层的 x/y 范围
box = dict(min=np.round(hv.min(0), 1).tolist(), max=np.round(hv.max(0), 1).tolist())
profile = []
for z0 in np.arange(math.floor(hv[:, 2].min()), math.ceil(hv[:, 2].max()), 5.):
    sel = hv[(hv[:, 2] >= z0) & (hv[:, 2] < z0+5)]
    if len(sel):
        profile.append(dict(z_mm=[float(z0), float(z0+5)], x_mm=np.round([sel[:, 0].min(), sel[:, 0].max()], 1).tolist(),
                            y_mm=np.round([sel[:, 1].min(), sel[:, 1].max()], 1).tolist(), vertices=int(len(sel))))
l7 = np.concatenate([v for _, v, _ in link7])
fo = np.concatenate([v for _, v, _ in fingers_open])+[0, 0, SHIFT]
result = dict(frame='H (Franka Hand), mm; real geometry (fingers +6.0 mm vs robosuite)',
              housing_geoms=[n for n, _, _ in visual], housing_bbox=box, housing_profile_every_5mm=profile,
              link7_bbox=dict(min=np.round(l7.min(0), 1).tolist(), max=np.round(l7.max(0), 1).tolist()),
              fingers_open_real_bbox=dict(min=np.round(fo.min(0), 1).tolist(), max=np.round(fo.max(0), 1).tolist()),
              camera=dict(lens_real=lens.tolist(), body_corners_real=corners.tolist(), tcp_real=tcp_real.tolist(),
                          tilt_deg=spec['tilt_from_hand_axis_deg'], lens_to_tcp_mm=spec['lens_to_real_grasp_point_mm']))
(out/'wrist_mount_geometry.json').write_text(json.dumps(result, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
print(json.dumps(dict(housing_bbox=box, link7_bbox=result['link7_bbox'], fingers_open_real_bbox=result['fingers_open_real_bbox']),
                 ensure_ascii=False), flush=True)

# 机身（真机）与外壳最近的点对：外壳每个顶点到盒子的精确距离
centre_b = np.array(spec['body']['centre_real']['H'])
_, axes_b, half_b = wms.d455_body_box(*wms.wrist_camera_pose(args.offset_mm/1000, args.height_mm/1000, spec['tilt_from_hand_axis_deg'])[:3],
                                      front_ahead_m=wms.GLASS_AHEAD_MM/1000)
half_b = half_b*1000
local = (hv-centre_b)@axes_b.T
nearest_on_box = centre_b+np.clip(local, -half_b, half_b)@axes_b
dist = np.linalg.norm(hv-nearest_on_box, axis=1)
k = int(dist.argmin())
gap = dict(distance_mm=round(float(dist[k]), 1), housing_point=np.round(hv[k], 1).tolist(),
           body_point=np.round(nearest_on_box[k], 1).tolist())
print('机身与外壳最近（外壳顶点，真机）:', gap, flush=True)
result['body_to_housing_nearest'] = gap
(out/'wrist_mount_geometry.json').write_text(json.dumps(result, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')

# ---------- 正交视图 ----------
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
for path in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in path:
        font_manager.fontManager.addfont(path)
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=path).get_name(), 'DejaVu Sans']
        break
plt.rcParams['axes.unicode_minus'] = False

EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def draw_mesh(ax, meshes, axes, color, label, shift=0., alpha=1.):
    first = True
    for _, v, f in meshes:
        pts = (v+[0, 0, shift])[:, axes]
        ax.add_collection(PolyCollection(pts[f], facecolors=color, edgecolors='none', alpha=alpha,
                                         label=label if first else None))
        first = False


def draw_box(ax, axes):
    from scipy.spatial import ConvexHull
    pts = corners[:, axes]
    hull = ConvexHull(pts)
    ax.fill(*pts[hull.vertices].T, color='#3b6fb6', alpha=.35, label='D455 机身（124×29×26 盒子）')
    for a, b in EDGES:
        ax.plot(*np.c_[pts[a], pts[b]], color='#1f4e8c', lw=.8)


fig, (side, top) = plt.subplots(1, 2, figsize=(15, 8.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
# 侧视图：横轴 x（相机一侧向右），纵轴 z（向下 = 指尖方向）
for ax, axes, title in ((side, [0, 2], '侧视图（沿 −y 方向看；横轴 x，纵轴 z，向下是指尖方向）'),
                        (top, [1, 0], '俯视图（从法兰往指尖方向看；横轴 y 为手指开合方向，纵轴 x）')):
    draw_mesh(ax, link7, axes, '#d9d9d9', 'link7（法兰后面）')
    draw_mesh(ax, visual, axes, '#a6a6a6', '手掌外壳')
    draw_mesh(ax, fingers_open, axes, '#595959', '手指（全开，真机位置）', shift=SHIFT)
    draw_box(ax, axes)
    ax.set_aspect('equal')
    ax.grid(True, lw=.3, alpha=.5)
    ax.set_title(title, fontsize=10)

# 侧视图标注
from matplotlib.patches import Arc
RED = '#c0392b'
side.axhline(0, color='k', lw=1)
side.text(-117, -3, '法兰面 z = 0', fontsize=8, va='bottom')
side.plot(*np.c_[lens[[0, 2]], tcp_real[[0, 2]]], color=RED, lw=1.2, ls='--', label='光轴（穿过抓取点）')
side.plot(*lens[[0, 2]], 'o', color=RED, ms=5)
side.plot(*tcp_real[[0, 2]], 'x', color=RED, ms=8, mew=2)
side.plot([lens[0], lens[0]], [lens[2], lens[2]+42], color=RED, lw=.7, ls=':')
side.add_patch(Arc(lens[[0, 2]], 64, 64, theta1=90, theta2=90+spec['tilt_from_hand_axis_deg'], color=RED, lw=1))
side.annotate(f'倾角 {spec["tilt_from_hand_axis_deg"]:.1f}°\n（光轴与手的轴线夹角）', xy=(lens[0]-10, lens[2]+30), xytext=(86, 70),
              fontsize=8, color=RED, arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
side.annotate(f'RGB 镜头光心\n(x {lens[0]:.1f}, z {lens[2]:.1f})', xy=lens[[0, 2]], xytext=(92, 30), fontsize=8, color=RED,
              arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
side.annotate(f'抓取点（两指尖中心）z = {tcp_real[2]:.1f}', xy=tcp_real[[0, 2]], xytext=(18, 128), fontsize=8, color=RED,
              arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
side.text(36, 62, f'镜头→抓取点\n{spec["lens_to_real_grasp_point_mm"]:.1f} mm', fontsize=8, color=RED)
# 尺寸线：镜头离手轴线 65、离法兰面 16
side.annotate('', xy=(0, -42), xytext=(lens[0], -42), arrowprops=dict(arrowstyle='<->', lw=.8))
side.plot([lens[0], lens[0]], [-46, lens[2]], color='k', lw=.4, ls=':')
side.text(lens[0]/2, -44, f'{lens[0]:.0f}（镜头离手轴线）', fontsize=8, ha='center', va='bottom')
side.annotate('', xy=(118, 0), xytext=(118, lens[2]), arrowprops=dict(arrowstyle='<->', lw=.8))
side.plot([lens[0], 120], [lens[2], lens[2]], color='k', lw=.4, ls=':')
side.text(120, lens[2]/2, f'{lens[2]:.0f}', fontsize=8, va='center')
# 机身 z 范围
zmin, zmax = corners[:, 2].min(), corners[:, 2].max()
for z in (zmin, zmax):
    side.plot([corners[:, 0].max(), 104], [z, z], color='#1f4e8c', lw=.4, ls=':')
side.annotate('', xy=(102, zmin), xytext=(102, zmax), arrowprops=dict(arrowstyle='<->', lw=.8, color='#1f4e8c'))
side.text(96, zmax+12, f'机身 z: {zmin:.1f} ～ {zmax:.1f}', fontsize=8, color='#1f4e8c', ha='right')
# 机身与外壳的最近间隙（真机）
hp, bp = np.array(gap['housing_point']), np.array(gap['body_point'])
side.plot([hp[0], bp[0]], [hp[2], bp[2]], color='#2e7d32', lw=1.6)
side.plot(*hp[[0, 2]], 'o', color='#2e7d32', ms=3)
side.plot(*bp[[0, 2]], 'o', color='#2e7d32', ms=3)
side.annotate(f'机身与外壳最近 {gap["distance_mm"]:.1f} mm\n（y = {abs(hp[1]):.0f} 处；支架要跨过这段）', xy=(hp+bp)[[0, 2]]/2, xytext=(-112, 32),
              fontsize=8, color='#2e7d32', arrowprops=dict(arrowstyle='-', color='#2e7d32', lw=.6))
side.set_xlim(-120, 132)
side.set_ylim(150, -55)
side.set_xlabel('x (mm)')
side.set_ylabel('z (mm)')
# 俯视图标注
top.plot(*lens[[1, 0]], 'o', color=RED, ms=5, label='RGB 镜头光心')
top.plot(0, 0, '+', color='k', ms=10)
top.text(3, -7, '手的轴线', fontsize=8)
ymin, ymax = corners[:, 1].min(), corners[:, 1].max()
xmin, xmax = corners[:, 0].min(), corners[:, 0].max()
top.annotate('', xy=(ymin, xmax+8), xytext=(ymax, xmax+8), arrowprops=dict(arrowstyle='<->', lw=.8, color='#1f4e8c'))
top.text((ymin+ymax)/2, xmax+10, f'机身 y: {ymin:.1f} ～ {ymax:.1f}（124 mm 长边沿手指开合方向）', fontsize=8, ha='center', color='#1f4e8c')
top.annotate('', xy=(ymax+8, xmin), xytext=(ymax+8, xmax), arrowprops=dict(arrowstyle='<->', lw=.8, color='#1f4e8c'))
top.text(ymax+10, (xmin+xmax)/2, f'x: {xmin:.1f} ～ {xmax:.1f}', fontsize=8, va='center', color='#1f4e8c')
top.annotate(f'镜头 (y 0, x {lens[0]:.0f})；镜头偏离机身中心 11.4 mm', xy=lens[[1, 0]], xytext=(-125, 36), fontsize=8, color=RED,
             arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
top.text(-125, -62, '外壳中间圆形区域的两个圆孔（约 x = ±25）：可能是手与法兰的连接螺钉，待实物确认', fontsize=7.5, color='#444')
top.set_xlim(-130, 130)
top.set_ylim(-70, 118)
top.set_xlabel('y (mm)，手指开合方向')
top.set_ylabel('x (mm)，相机一侧为 +x')
handles, labels = side.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=6, fontsize=9, frameon=False)
fig.suptitle(f'腕部 D455 安装位置（偏移 {lens[0]:.0f} mm，真机镜头离法兰面 {lens[2]:.0f} mm，倾角 {spec["tilt_from_hand_axis_deg"]:.1f}°）— 真机几何，Franka Hand 坐标系 H', fontsize=11)
fig.tight_layout(rect=(0, .05, 1, .96))
fig.savefig(out/'wrist_mount_views.png', dpi=150)
print(json.dumps(dict(event='written', views=str(out/'wrist_mount_views.png'), geometry=str(out/'wrist_mount_geometry.json'))), flush=True)
