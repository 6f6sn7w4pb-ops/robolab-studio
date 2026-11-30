"""Read-only view of the pilot index, separate from collecting data."""
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from .i18n import language_manager, set_text, tr
from .p1_panel import open_directory
from .parts import part_label_zh, valid_part_name


PILOT_INDEX = 'robolab.p4_pilot_index.v1'
OSC_INDEX = 'robolab.p4_osc_audit.v1'
DATASET_INDEX = 'robolab.p4_dataset_index.v1'
LIMITS = {PILOT_INDEX: (1_000_000, 25), OSC_INDEX: (1_000_000, 25), DATASET_INDEX: (8_000_000, 1000)}
SPLITS = {'train':'训练划分', 'validation':'验证划分', 'test_unseen':'未见形状族', 'control':'物理对照',
          'osc_check':'OSC 闭环', 'test_instance':'已见形状族新实例'}
STATE = {'recording':'采集中', 'finalized':'已结束', 'cancelled':'已取消', 'verification_error':'校验出错'}


def read_pilot_index(path):
    with path.open('rb') as stream:
        payload = stream.read(max(size for size, _ in LIMITS.values())+1)
    data = json.loads(payload)
    if data.get('schema') not in LIMITS or data.get('status') not in STATE:
        raise ValueError('Invalid P4 results index')
    max_bytes, max_runs = LIMITS[data['schema']]
    if len(payload) > max_bytes:
        raise ValueError('P4 results index is too large')
    runs = data.get('runs')
    if not isinstance(runs, list) or len(runs) > max_runs:
        raise ValueError('Invalid P4 pilot runs')
    for run in runs:
        if (run['split'] not in SPLITS or not valid_part_name(run['part'])
                or type(run['files_verified']) is not bool
                or Path(run['path']).is_absolute()
                or not (path.parent/run['path']).resolve().is_relative_to(path.parent.resolve())):
            raise ValueError('Invalid P4 pilot row')
        if run['files_verified'] and type(run.get('outcome', {}).get('passed')) is not bool:
            raise ValueError('Verified P4 pilot row lacks a physical verdict')
        if not all(valid_part_name(part) for part in run.get('outcome', {}).get('held_parts', [])):
            raise ValueError('Invalid P4 pilot held part')
    return data


class PilotSummary(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path
        self.data = read_pilot_index(path)
        self.is_dataset = self.data['schema'] == DATASET_INDEX
        self.is_osc = self.data['schema'] in (OSC_INDEX, DATASET_INDEX)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1010 if self.is_dataset else 860, 550)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.detail)
        row = QHBoxLayout()
        row.addStretch()
        self.open_record = QPushButton()
        self.open_record.clicked.connect(self.open_selected)
        row.addWidget(self.open_record)
        layout.addLayout(row)
        self.table.itemSelectionChanged.connect(self.show_detail)
        language_manager().changed.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        title = 'P4 OSC 数据集' if self.is_dataset else 'P4 OSC 验收' if self.is_osc else 'P4 试采汇总'
        set_text(self, title, method='setWindowTitle')
        set_text(self.open_record, '打开结果目录')
        runs = self.data['runs']
        indexed = [run for run in runs if run['split'] != 'control']
        successes = sum(run['files_verified'] and run.get('outcome', {}).get('passed') is True for run in indexed)
        controls = len(runs)-len(indexed)
        if self.is_dataset:
            expected = sum(run['files_verified'] and run.get('expected_outcome_verified') is True
                           for run in runs if run['split'] == 'control')
            set_text(self.status, '数据集状态：{state} · 演示通过 {passed}/{total} · 阻挡对照按预期失败 {expected}/{controls} · '
                     '已复执行校验 {verified}/{planned}', state=tr(STATE[self.data['status']]), passed=successes,
                     total=len(indexed), expected=expected, controls=controls,
                     verified=sum(run['files_verified'] for run in runs), planned=len(runs))
        else:
            template = ('OSC 验收状态：{state} · 任务通过 {passed}/{total} · 独立物理对照 {controls} 条'
                        if self.is_osc else '试采状态：{state} · 任务通过 {passed}/{total} · 独立物理对照 {controls} 条')
            set_text(self.status, template,
                     state=tr(STATE[self.data['status']]), passed=successes, total=len(indexed), controls=controls)
        self.table.setHeaderLabels([tr('场景'), tr('用途' if self.is_osc and not self.is_dataset else '划分'),
                                    tr('指定部位'), tr('实际夹持'), tr('结果'), tr('双 RGB 对数')])
        # Dataset scene ids are longer (family-split-index), so that view gets wider columns.
        widths = (265, 165, 120, 105, 110, 85) if self.is_dataset else (175, 125, 90, 105, 110, 85)
        for index, size in enumerate(widths):
            self.table.setColumnWidth(index, size)
        selection = self.table.indexOfTopLevelItem(self.table.currentItem())
        self.table.clear()
        for run in runs:
            outcome = run.get('outcome', {})
            held = ', '.join(tr(part_label_zh(part)) for part in outcome.get('held_parts', [])) or '—'
            verdict = ('通过' if outcome.get('passed') is True else '未通过') if run['files_verified'] else '未校验'
            item = QTreeWidgetItem([run['scene_id'], tr(SPLITS[run['split']]), tr(part_label_zh(run['part'])), held,
                                   tr(verdict), str(run.get('rgb_pairs', '—'))])
            item.setData(0, Qt.ItemDataRole.UserRole, run)
            self.table.addTopLevelItem(item)
        if runs:
            self.table.setCurrentItem(self.table.topLevelItem(max(0, selection)))
        self.show_detail()

    def selected(self):
        item = self.table.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def show_detail(self):
        run = self.selected()
        self.open_record.setEnabled(run is not None)
        if run is None:
            self.detail.clear()
        else:
            text = run.get('instruction', {}).get(language_manager().language, '')+'\n'+run['path']
            if self.is_dataset and run.get('failure_reasons'):
                text += '\n'+tr('未通过原因：{reasons}', reasons=', '.join(run['failure_reasons']))
            replay = run.get('replay')
            if self.is_osc and run['files_verified'] and replay:
                text += '\n'+tr('已复执行 {ticks} 个 OSC 动作 · 最大 qpos 差 {error:g}',
                                 ticks=replay['ticks'], error=replay['max_qpos_difference'])
            self.detail.setText(text)

    def open_selected(self):
        run = self.selected()
        if run:
            directory = (self.path.parent/run['path']).resolve()
            if directory.is_relative_to(self.path.parent.resolve()) and directory.is_dir():
                open_directory(directory)
