# P5 闭环评估：协议与结果格式

P5 批的用途是在 P4-D 数据集的测试场景上，**批量、可复现地**闭环评估任意策略，并统一给出成功率、部位命中率和碰撞率。代码在 [robolab/p5_eval.py](../robolab/p5_eval.py)，入口是 [scripts/run_p5_eval.py](../scripts/run_p5_eval.py)，桌面查看在 [robolab/p5_eval_view.py](../robolab/p5_eval_view.py)。

P5-B 在此基础上加了三样东西（第 6、7 节）：扩展测试场景集、只用于评估的场景条件（圆柱防滚、外观变化），以及多次运行的对比报表。实现与验收见 [P5B_REPORT.md](P5B_REPORT.md)。

## 1. 闭环协议（每个 tick 50 ms）

1. **观测**：在当前状态上生成观测，这个状态就是下一个动作开始作用的求解器状态，和数据集里一帧 RGB 的定义相同。
   - 两路 224×224 RGB：agentview 和 robot0_eye_in_hand，左上角为原点（canonical）。
   - 8 维状态：与 HDF5 训练视图同一个 `StateReader`，即 grip site 位置、robot0_right_hand 姿态的轴角、两个手指关节。实验室数据集的状态在机械臂底座坐标系里，见第 8 节。
   - 7 个臂关节角，相机 K / T_world_camera，以及指令（`--language en|zh`）。
2. **策略**：返回 1–32 个归一化的 7 维 OSC_POSE 动作 `[dx,dy,dz,rx,ry,rz,gripper] ∈ [-1,1]`。
   - 默认整块执行完再查询下一次；`--execute-steps N` 表示每块只执行前 N 个。
   - 返回格式不合规，或者数值超出 [-1,1]，本条记为 `policy_error`，算失败，不会被裁剪后继续执行。
   - 评估框架本身不裁剪。π₀.₅ 的桥接服务在返回前按自己的规则裁剪：夹爪总是裁剪到 ±1，机械臂超出不到 0.05 的裁剪，见 [VLA_INTEGRATION.md](VLA_INTEGRATION.md)。
3. **执行**：交给数据集采集时的同一套代码执行，即 robosuite 1.4.1 SingleArm/OSC_POSE，每个周期 25 个 2 ms 子步，首子步做接触采样。
4. **判定**：逐 tick 送入数据集用的 `PartEvidence`，包括双指 pad 部位、抬升和持续时间，接触力阈值 0.2 N。时长固定为 `--horizon`，默认 222 tick，即 11.1 s，与示范长度相同。成功后不会提前结束，所以碰撞统计覆盖整条轨迹。

策略什么时候“看到”画面、动作作用在哪个状态上，与训练数据完全一致。教师参照组的逐帧比对证明了这一点，见 [P5_REPORT.md](P5_REPORT.md)。

## 2. 指标定义（metrics v2）

实验室场景用 v3：在下表之外，还统计手臂和夹爪外壳碰到桌子或障碍物，见第 8 节。

| 指标 | 定义 |
| --- | --- |
| 成功 success | 同时满足以下条件：<br>• 指定部位被双指 pad 夹住，抬升 ≥ 10 cm 并持续 ≥ 1 s；<br>• 其他类型的部位都没有被这样夹持（两段式短棒就是另一端）；<br>• 手指与障碍物、地面没有承载接触；<br>• 障碍物位移 < 2 mm；<br>• 没有策略或仿真错误。 |
| 部位命中 part_hit | 双指 pad 同时在指定部位上，连续 ≥ 0.2 s，不要求抬起 |
| 错部位 wrong_part_contacted | 任何一个其他类型的部位满足同样的条件（两段式短棒就是另一端） |
| 接触时部位正确率 | 在碰到过任一部位的条目中，只碰指定部位的比例。用来把“部位选错”和“没抓到”分开 |
| 抬起 lifted | 双指都接触目标，抬升 ≥ 10 cm，并持续 ≥ 1 s（不区分部位） |
| 碰撞 collision | 手指与障碍或地面有承载接触，或障碍物相对静置位姿位移 ≥ 2 mm |
| 接触前扰动 | 第一次采样到指尖接触目标的 tick 之前一个 tick 为止，目标转动 ≥ 1° 或移动 ≥ 1 mm。接触在 tick 开头采样，手指可能在前一个 tick 内部已经碰到物体，所以那个 tick 不计入（v2）。**只作诊断**，不计入成功。另外，有 4 个圆柱测试场景的物体会自发转动，见 P5_REPORT 第 4 节 |
| 成功用时 | 满足夹持 1 s 条件的 tick，乘以 0.05 s |

- 障碍物和目标的参考位姿都取第 11 个 tick 结束时，与数据集指标 v3 一致，用来排除开始阶段物体落到地面的约 1 mm 位移。
- 接触采样只覆盖手指，机械臂其他连杆碰到物体时只能通过物体位移间接发现。
- `--resummarize` 遇到旧版本指标时，会根据 trace.jsonl 重算，并标记 `recomputed_from_files`。
- 分组统计按划分、形状族、部位、说法（已见/留出）以及划分×说法给出。比例都附 95% Wilson 区间。

## 3. 策略接口

| `--policy` | 说明 |
| --- | --- |
| `teacher` | P4 规则教师，每个 tick 从实时仿真读部位位置。**特权策略，只作参照上限**，不是学习得到的模型 |
| `wrong_part_teacher` | 同一个教师，故意去抓部位表里第一个类型不同、能抓的部位（两段式短棒就是另一端）。用来证明部位指标能区分“抬起了，但部位错了” |
| `grasp_teacher` | 新数据生成器的通用规则教师（`robolab/grasp_teacher.py`）：检查过碰撞和可达性的两指夹法，路线时长按距离算，20% 的条目带纠错段。**特权策略，只作参照上限**。用 `--horizon 300`。规划失败时不出手，原因记在结果的 `policy.planning_failure` 里 |
| `adapter:<name>` | 任何已注册的 `VlaAdapter`，经 `robolab.observation.v1` 桥接，图像默认用无损 PNG 发送（见下面“图像编码”）。`adapter:mock` 是无模型自检；实验室端的推理服务用 `--endpoint http://…` 接入，π₀.₅ 的适配器叫 `pi05` |

桥接观测在 v1 字段之外还带有以下字段，服务端可以据此确认数据约定：
- `state_layout='p4_training_view_v1'`（实验室数据集是 `lab_training_view_v2`，状态在底座坐标系里，见第 8 节）
- `image_convention='canonical_top_left'`
- `action_space`
- `episode_tick`

openpi 的 LIBERO 例子把图像旋转 180°，这一步在适配器或服务端做，等价于 `canonical[:, ::-1]`，见 P4_DATASET_FORMAT.md。

**图像编码（`--image-encoding`，2026-11-25 起）**

- `png`（默认）：无损。模型收到的两路图像，和训练视图（以及由它转出的 LeRobot 数据）里同一时刻的图像逐像素相同；关键帧也正好是模型看到的画面。
- `jpeg`：质量 95，有损。2026-11-25 之前的所有适配器评估（包括旧布局的零样本 M0）都是这样发的，像素会有细微变化，和训练数据不再逐字节一致。只在需要复现旧运行时使用。
- 编码记在 `eval_config.json` 和 `summary.json` 的 `policy_spec.image_encoding`，每条 `result.json` 的 `policy.image_encoding` 也有。旧运行的配置里没有这个字段，按 JPEG 处理；`--resume` 沿用原运行的编码。
- 规则教师直接读仿真，不经过图像编码，这个选项对它不起作用。
- 桌面界面里的“单次观察 → 动作测试”仍然发 JPEG，它只用来检查接口，不用于实验。

## 4. 输出目录

```
<output>/eval_config.json     策略说明、数据集与计划 sha、场景集及其 sha、场景条件、划分、语言、时长、阈值、代码提交
<output>/episodes/<case_id>/
    result.json               场景、指令、实际施加的场景条件（scene_variant）、PartEvidence 结果、指标、失败原因、可选的参考比对
    trace.jsonl               每个 tick：动作、是否查询策略、8 维状态、目标和障碍位姿、双指部位、抬升、接触计数
    keyframes/NNNN_<camera>.png   每 20 tick 一对，另加最后一帧；是策略实际看到的图像
    timing.json               墙钟时间与策略延迟（不参与逐字节比较）
<output>/recheck/<case_id>/   抽样重跑，与 episodes/ 逐字节比较
<output>/summary.json         schema robolab.p5_eval_summary.v1；分组统计、对照组、复跑和参考比对、每条概要
<output>/logs/
```

## 5. 复现和资源

- 场景来自数据集的 `plan.json`。载入时会按代码和种子重新生成计划，并核对 sha。
- 确定性策略的结果文件、轨迹和关键帧可以逐字节复现，`--recheck K` 会在每个划分抽一条重跑。
- π₀.₅ 这类流匹配模型每次推理要用随机噪声。openpi 桥接服务默认按观测内容固定噪声（`--noise seeded`，见 [VLA_INTEGRATION.md](VLA_INTEGRATION.md)），同一个观测总是得到同一份噪声，和请求到达的先后无关。整条复跑能否逐字节一致，还取决于显卡上的计算是否确定，以 `--recheck` 的结果为准。零样本 M0 用的是旧方式（噪声取决于请求顺序），复跑不一致是预期的。
- 加 `--reference` 时，每个 tick 都与数据集里同一 case 比较：原始轨迹的动作和 qpos，以及 HDF5 训练视图的两路图像和 8 维状态。记录每一类第一次出现差异的 tick。
- `--resume` 会跳过已完成的条目；写到一半的目录移到 `discarded/`。`--resummarize` 只用已有文件重建汇总，不重新仿真。
- 每个进程约占 2.7 GB 内存。启动前读取 MemAvailable，自动限制 `--workers`（最多 4 个）。

```bash
bash scripts/launch.sh --p5-eval --policy teacher --splits test_instance,test_unseen,control --reference --workers 2 --output-dir outputs/p5_eval_teacher
```

```bash
bash scripts/launch.sh --p5-eval --policy adapter:mock --workers 2 --output-dir outputs/p5_eval_mock
```

```bash
bash scripts/launch.sh --p5-gui-test
```

桌面端操作：在 P4 面板选择结果文件，选中 `summary.json` 就会打开 P5 评估窗口。窗口里有分组比例、逐条结果、失败原因和关键帧滑块，可以切换中英文。

## 6. 场景集与评估条件（P5-B）

以下选项只影响评估，不改动 P4-D 数据集；写入 `eval_config.json`、每条 `result.json`（`scene_variant`）和 `summary.json`（`conditions`）。旧的运行目录没有这些字段，读取时按“数据集场景、无防滚、标准外观”处理。

| 选项 | 作用 |
| --- | --- |
| `--scene-set dataset` | 默认。只用数据集计划里的测试条目：test_instance 24、test_unseen 40 |
| `--scene-set extended` | 再加 176 条额外测试条目：盒体、圆柱各 24 个新场景，椭球 40 个新场景，各乘粗端/细端；一半用留出说法。合计每个测试划分 120 条（60 个场景），共 240 条 |
| `--anti-roll` | 圆柱族的目标与地面之间改用显式接触对，加入扭转和滚动摩擦（condim 6），消除静置时绕长轴的缓慢自转。手指、障碍物和机械臂的接触不变 |
| `--appearance …` | 按场景确定的外观变化：`lighting`、`background`、`objects` 任意组合，或 `all`。只改渲染字段，物理不变 |

- **扩展场景**：用与数据集相同的采样器、范围和提示词池生成，种子 20261112，场景 id 带 `-x` 前缀（如 `ellipsoid_step-test_unseen-x007`）。生成时与**整份**数据集计划（包括训练集和验证集）一起做划分审计：形状实例、布局、未见形状族和留出说法都不会和训练数据重合。额外条目没有录制的示范，`--reference` 只对数据集里的条目生效。
- **防滚**：原来的动态接触只有滑动摩擦（condim 3），圆柱放在地上时几乎没有抵抗滚动的力。防滚用显式 `pair`，摩擦、solref 和 solimp 都取 MuJoCo 对这两个几何体默认混合出的值，只把 condim 提到 6（扭转 0.02、滚动 0.001），并用 `exclude` 去掉原来的动态接触。盒体和椭球不受影响。
- **外观**：参数由场景 id 和固定种子决定，同一场景的粗端/细端两条看到的外观相同；具体数值记在 `scene_variant.appearance` 里。
  - `lighting`：两盏灯的亮度（原值的 0.55–1.15 倍）、色温、水平位置和高度、环境光、高光，各 50% 概率开阴影；头灯亮度。灯的朝向不变，因为对准工作区会让 224 像素的画面过曝。
  - `background`：地面纹理在木地板和墙面灰泥之间二选一，再加上平铺密度和颜色色调；墙面色调。`tex-living_room` 试过但没有采用，它是迷彩一样的拼贴，其中的橙色块很像目标物。
  - `objects`：目标物颜色（粗、细两部分同色，颜色不能透露哪一端是哪个部位）和障碍物颜色，两者色相至少相差 60°。
- **参考比对**里新增 `physics_identical`：只比较动作、qpos 和判定结果，不比较图像。外观变化下，教师策略应当物理完全一致，同时图像不同。汇总的 `harness_checks.reference_physics_identical` 给出整体结论。

建议的模型评估命令（实验室端，接入推理服务后）：

```bash
bash scripts/launch.sh --p5-eval --policy adapter:<name> --endpoint http://HOST:PORT --scene-set extended --anti-roll --workers 2 --output-dir outputs/p5_eval_<model>_extended
```

```bash
bash scripts/launch.sh --p5-eval --policy adapter:<name> --endpoint http://HOST:PORT --scene-set extended --anti-roll --appearance all --workers 2 --output-dir outputs/p5_eval_<model>_extended_appearance
```

## 7. 对比报表

[scripts/compare_p5_evals.py](../scripts/compare_p5_evals.py)（代码在 [robolab/p5_compare.py](../robolab/p5_compare.py)）读入 2–8 个已完成的运行目录，只读文件，不做仿真。

- 先找出所有运行都评估过的非对照条目，所有比例都在这批**共享条目**上重算，保证比较的是同一批场景和指令。各运行条目范围不同、状态未完成，或计划 sha、时长、语言、动作块设置不一致时，会给出警告。模型运行之间的图像编码不同（例如一个是 JPEG 时代的旧运行、一个是 PNG）也会警告，因为两边模型看到的输入不一样。
- 每两个运行之间，对成功、部位命中、碰撞三项做配对比较：都成立、仅 A、仅 B、都不成立，差值，以及双侧精确 McNemar 检验的 p 值。多组比较时需要自己做多重比较校正。
- 输出：
  - `comparison.json`：全部数字和每次运行的出处（路径、策略、条件、复跑和参考检查）；
  - `comparison.md`：可以直接放进报告的表格，包括总体、每个划分、划分 × 说法、成对检验和未通过原因；
  - `episodes.csv`：每条共享条目一行，每个运行、每个指标一列（0/1），方便另做统计；
  - `figures/rates_overall.png`、`figures/success_by_split.png`：分组柱状图，带 95% Wilson 区间。系统里没有中文字体，所以图中文字用英文。

```bash
bash scripts/launch.sh --p5-compare --output-dir outputs/p5b_compare_harness teacher=outputs/p5_eval_teacher wrong-part=outputs/p5_eval_wrong_part mock=outputs/p5_eval_mock
```

运行参数写成 `标签=目录`，标签会用在表格和图例里；不写标签时用目录名。

## 8. 实验室数据集（A0-4c2，2026-12-02）

`--dataset` 也可以是用 `scripts/build_lab_dataset.py` 采集、门槛通过的实验室数据集（计划格式 `robolab.lab_dataset_plan.v2`）。例如：

```bash
python scripts/run_p5_eval.py --policy grasp_teacher --dataset outputs/lab_a0 \
    --splits validation,test_instance,control --reference --workers 4 --output-dir outputs/lab_a0_eval_teacher
```

和 P4 数据集的区别：

| | P4 数据集 | 实验室数据集 |
| --- | --- | --- |
| 评估哪些条 | 计划里所选划分的条目 | 所选划分里**入选**的示范（教师做不到的场景已由备用场景顶替），选了 `control` 时再加阻挡对照 |
| 观测格式 `observation_layout` | `p4_training_view_v1`：状态是世界坐标 | `lab_training_view_v2`：状态在机械臂底座坐标系里，和训练文件 v2 用同一个读取器 `BaseStateReader` |
| 指标 | v2 | v3：v2 的全部指标，加上手臂和夹爪外壳的接触（下表） |
| 默认时长 | 222 步 | 300 步（决定 3） |
| 指令 | 英文或中文 | 只有英文 |
| 场景条件 | 可以用扩展场景集、圆柱防滚、外观变化 | 都不支持（实验室场景自带防滚设置），命令行直接拒绝 |
| 和录制比对（`--reference`） | 整条比，结果也要相同 | 只比录制覆盖的那些步（录制在教师计划结束时就停），再加上成败判定相同 |

**指标 v3 新增的三项**（只在实验室场景）：

| 指标 | 定义 |
| --- | --- |
| `arm_contact_ticks` | 手臂或夹爪外壳碰到机器人以外任何东西的步数，包括正在抓的物体 |
| `arm_environment_ticks` | 其中碰到桌子或障碍物的步数（不算正在抓的物体），和录制里同名字段的定义相同 |
| `arm_environment_contact` | 上面的步数大于 0。算作碰撞 `collision`，并判失败，失败原因写 `arm_environment_contact`；分组统计里多一个同名比率 |

- 每一步执行后记录接触，用的是录制时同一个函数 `robot_environment_contacts`。
- `result.json` 多存一份部位表 `part_table`，`--resummarize` 可以只靠文件重算指标。
- 桥接观测的 `state_layout` 跟着变成 `lab_training_view_v2`，推理服务据此知道状态在底座坐标系里。
- P4 数据集的评估完全不变：观测格式、指标 v2、指标的键都和原来一样，逐字节核对过（见下）。

**验证**：

- **a0 上用教师评估**（`outputs/lab_a0_eval_teacher`；验证集 24 条、新个体测试 60 条、4 条对照；4 个进程约 5 分钟）：
  - 84/84 成功；碰撞 0（其中手臂或外壳碰环境 0）；错部位 0；接触前碰动物体 0；平均成功用时 10.2 s。
  - 4 条阻挡对照都失败（教师在规划时就拒绝出手）。
  - **和录制比对：88 条全部逐字节相同**。84 条入选示范在录制覆盖的每一步，动作、物理状态、两张图像和状态都和录制及训练文件 v2 相同，说明评估时模型看到的和训练数据完全一致。4 条对照比了动作和物理状态（对照不进训练文件）。
  - 复查重跑 2 条，逐字节相同。
- **旧流程不变**：
  - 重新生成 8 条 P4 示范：除了记录耗时的两个字段，所有文件逐字节相同；
  - 68 条教师评估：1,904 个文件和存档逐字节相同；
  - 12 条错部位评估：逐条结果和存档相同。

