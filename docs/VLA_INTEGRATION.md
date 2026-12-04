# VLA 接入与轻量测试

本轮目标是将物理仿真、动作来源和模型状态分开。OpenVLA-OFT 是软件开发阶段的首个 VLA Adapter，不代表最终毕业设计模型。后续以 π₀.₅ / openpi 为基础，参考 G³VLA 多相机几何并增加 Gripper-Centric Contact 预测。

## 当前实际状态

- 已检查 WSL / Windows 默认 Hugging Face 缓存、WSL 指定的 HF 环境变量路径及 `/home/openvla/projects`。在这些路径中没有发现文件齐全的 OpenVLA-OFT 权重候选。证据：`evidence/weight-scan.json`。
- 没有下载模型、安装新依赖、启动微调或在 GPU 上加载 VLA。
- Mock 已通过真实相机输入、动作输出与官方 LIBERO OSC 控制器的物理集成测试。
- 默认汤罐任务的规则抓取自检已通过 LIBERO 成功判定；它使用仿真真值与 IK，不是 VLA 结果。
- 真实 VLA 模型加载和真实模型推理尚未验证，因为没有可用权重或服务地址。相关按钮不会将配置或 Mock 标为真实模型成功。

## 使用新界面

更新代码后关闭旧窗口，再通过 Windows 启动入口重新打开。打开右侧“策略 / 自检”页：

1. 点击“扫描本地权重（只读）”查看当前文件检查结果。
2. 保持 `Mock Policy`，点击“配置 / 检查模型目录”。此时状态为 **Mock 已就绪（非模型）**。
3. 点击“单次观察 → 动作测试”：采集两路真实仿真 RGB、8 维本体状态和任务文字，返回 Mock 动作；此操作不推进物理时间。
4. 点击“执行已配置策略”：Mock 动作经过官方 LIBERO 的 OSC 控制器推进物理仿真，显示步数、进度及动作来源。默认最多 20 步。Mock 的小幅抬手动作仅验证接口，不尝试完成抓取。
5. 使用“暂停”冻结物理/策略执行，“启动物理仿真”继续当前执行；“结束策略”停止动作来源并保留当前姿态。“停止/重置”则恢复编辑基准。
6. 如需看到完整抓取，在默认 LIBERO-Object 第一个任务上点击“运行规则抓取自检（非 VLA）”。约 22 秒仿真时间内完成接近、对齐、夹紧、抬起、移至篮子、松开和检查。其他任务尚未实现规则控制。

工具栏的“启动物理仿真”只推进时间、碰撞和已有关节伺服目标；它不会根据任务文字自动生成动作。

## 模型状态

| 状态 | 条件 | 不代表什么 |
| --- | --- | --- |
| 仅配置 | 选定适配器或配置了地址/目录 | 不代表权重存在 |
| 权重文件已找到 | 配置、tokenizer、模型分片、OFT action head、本体状态 projector 等文件检查齐全 | 不代表张量内容有效，不代表已占用 GPU |
| 模型已加载 | 独立真实推理服务完成初始化，并报告对应模型已加载 | 不代表实际推理调用成功 |
| 真实推理通过 | 真正模型的推理请求返回有限且符合动作空间的动作 | 不代表机器人任务成功 |
| Mock 已就绪 | 无模型的测试适配器可工作 | 不会将 `model_loaded` 或 `real_inference_verified` 设为真 |

另有独立的 **任务执行结果**：LIBERO 成功判定与模型状态分开。规则抓取可以成功，但模型状态仍保持未加载。Mock 完成只表示接口执行到达步数上限。

## 架构与替换模型

`robolab/policy.py` 仅依赖标准库，不导入 MuJoCo、Qt、PyTorch 或 TensorFlow。`VlaAdapter` 包含 `status / load / predict / close`，通过注册表创建。

- `MockPolicy`：确定性、小幅、有限的 LIBERO OSC 动作，无模型权重。
- `OpenVLAOFTAdapter`：只读检查本地 checkpoint；通过独立 HTTP 推理服务加载/推理。不会隐式下载或加载模型。
- `HttpPolicy`：RoboLab 桥接协议客户端；没有假设官方 OpenVLA 或 openpi 已提供这个 HTTP API。
- `task_control.LiberoRuntime`：负责将规范动作送入官方 LIBERO OSC，并同步真实模拟状态；模型适配器不直接写机器人或物体位姿。
- `task_control.PolicyExecution`：按 20 Hz 消费动作块；网络推理在独立线程中执行，MuJoCo、相机和 GL 仍由后端主线程访问。等待推理时不虚构动作或推进物理时间。结束后丢弃未执行动作。

后续 π₀.₅ / openpi 适配器可将统一观察映射为 openpi 所需的键名和格式，将其输出映射为同一动作合同。G³VLA 几何模块和 Gripper-Centric Contact 可作为适配器内的模型组件或包装器；仿真器和 GUI 不需要依赖这些模型的内部实现。

注册新适配器：

```python
from robolab.policy import register_vla_adapter
register_vla_adapter('pi05', MyOpenpiAdapter)
```

安装型插件可以提供 `robolab.vla_adapters` entry point，映射名称到 factory。GUI 从后端的 adapter catalog 读取选项。factory 接受通用 `checkpoint`、`endpoint` 参数，模型专用转换封装在适配器内。不要向原有环境自动安装插件；未来也可以通过独立服务封装模型运行环境。

## 观察和动作合同

观察版本 `robolab.observation.v1` 包含：

- `instruction`、`sim_time`、`observation_id`。
- 两路 224×224 RGB：`agentview`、`robot0_eye_in_hand`。相机来自真实 MuJoCo 场景，使用方形渲染视口，统一为图像左上角原点的标准 RGB。模型训练专用的翻转/裁剪由模型适配器负责，仿真器不包含 OpenVLA 专用图像变换。
- 图像编码 `encoding` 是 `png_base64`（无损）或 `jpeg_base64`，`validate_observation` 按文件头核对。P5 批量评估从 2026-11-25 起默认发 PNG，模型收到的像素和训练数据逐字节相同（`--image-encoding`，见 [P5_EVAL_FORMAT.md](P5_EVAL_FORMAT.md) 第 3 节）；桌面界面的单次观察测试仍发 JPEG。
- `proprio`：末端世界位置 3、旋转轴角 3、两指关节位置 2，共 8 维；另附 7 个实际关节位置。
- `calibration`：两相机的仿真内参 K、`T_world_camera`、图像旋转和轴方向约定；腕部外参每次观察更新。这是后续几何模块的输入结构，尚未完成 G³VLA 几何训练或精度评测。

动作合同为 `libero_osc_7d`：归一化的末端平移增量 3、旋转增量 3、夹爪指令 1。它不是七个关节角。OpenVLA-OFT 桥接器调用官方 `process_action` 处理夹爪约定，动作会经范围及有限值检查再交给 LIBERO。

第一版策略执行要求使用未添加额外编辑器刚体的 LIBERO 场景。编辑器自由视角不作为模型训练视角。多模型动作空间转换由适配器负责，不能直接把别的机器人或基座模型的动作套用到 Panda。

OFT 桥接器按本机 robosuite 1.4.1 的 `opengl` 原始图像与 OFT 辅助函数的 180 度旋转组合处理输入。MuJoCo `Renderer` 已经做了上下翻转，因此从规范图像到 OFT 的等价变换是水平翻转；其等价性有独立像素数组测试。规范观察和相机 K/T 保持不变，后续 openpi / 几何模块可以采用自己的图像转换。

## 有权重或远程设备后的真实接入

选择 `OpenVLA-OFT`，填写本地完整目录可先做文件检查。缺少文件只会显示未就绪，不会补下载。

提供了可选的 OpenVLA-OFT 桥接服务：

```bash
cd /home/openvla/projects/robolab-studio
# 仅检查文件，不导入 torch/tensorflow，不加载权重：
/home/openvla/venvs/openvla-oft/bin/python -m robolab.openvla_service \
  --checkpoint /path/to/local/complete-checkpoint --check

# 仅在有权重、显存及依赖的设备上，明确执行此命令才会加载模型：
PYTHONPATH="$PWD:/home/openvla/projects/openvla-oft:/home/openvla/projects/LIBERO" \
/path/to/model-environment/bin/python -m robolab.openvla_service \
  --checkpoint /path/to/local/complete-checkpoint --serve --precision int4
```

第二条命令本轮**没有执行**。量化不保证能在 8 GB 显存上与仿真同时运行，运行环境还需具备相应量化依赖。优先可在更大显存设备上启动服务，通过隧道访问其 localhost 端口。GUI 填写桥接地址，点击“连接真实推理服务”，再进行单次观察/推理测试。

服务只接受本地已有 checkpoint，不下载；OFT 原有 helper 会同步配置文件，因此桥接器把小型元数据复制到项目 `model-cache/`，大权重只做只读链接，避免改写原 checkpoint 或 OpenVLA-OFT 源码。服务器必须成功初始化真实模型后才提供 `model_loaded=true`。

桥接协议 v1：`GET /health`，`POST /predict`。真实模型响应必须明确 `real_inference=true`、`is_mock=false`，且动作空间正确。带 `test_backend=true` 的服务不能被 OFT Adapter 接纳为真实模型。

## openpi（π₀.₅）桥接服务

`scripts/serve_openpi_bridge.py` 在 openpi 自己的环境里加载模型，对外说同一套桥接协议 v1；评估端的适配器叫 `pi05`（`robolab/policy.py` 的 `OpenpiAdapter`）。启动和评估命令见 [LAB_ZEROSHOT_REPORT.md](LAB_ZEROSHOT_REPORT.md) 第 7 节。

| 环节 | 做法 |
| --- | --- |
| 图像 | 解码 PNG 或 JPEG，再水平翻转 `image[:, ::-1]`，即 openpi LIBERO 示例的“原始帧旋转 180°” |
| 状态和指令 | 8 维状态原样传入；`pi05_libero` 的配置（`discrete_state_input=False`）实际不读它 |
| 输出 | 按 `robolab-action-bounds-v3`（2026-12-04 起）把动作限制在 [−1, 1]：**机械臂 6 维**在评估要执行的那几步里（请求里的 `execute_steps`，即动作块的前几步；请求没说时是整个动作块），超出不到 0.05 的裁剪并报告，超出更多的返回错误、不裁剪；动作块里**不会执行的后几步**，机械臂无论超出多少都裁剪并报告。**夹爪一维**总是裁剪到 ±1 并报告，因为 robosuite 的 Panda 夹爪只看指令的正负号（`PandaGripper.format_action` 用 `np.sign`），裁剪不改变仿真里的动作，和 openpi 官方 LIBERO 客户端直接交给 robosuite 的效果一样。评估端（`robolab/p5_eval.py` 的 `AdapterPolicy`）每条评估开始时从 `--execute-steps` 得知每块执行几步，每次请求都带上；`--execute-steps 0`（执行整块）时不带。响应里 `arm_max_excess` 是整个动作块的机械臂最大超出量，`checked_steps`、`checked_arm_max_excess` 是检查了几步、这几步里的最大超出量；`/stats` 分开报告夹爪与机械臂的裁剪次数、最大超出量，夹爪超出 0.5 以上的响应、后几步机械臂超出 0.05 以上的响应（`unexecuted_arm_over_tolerance_responses`，v2 会判错）另外计数。`/health` 的 `action_bounds` 写明规则，评估结果里记在 `adapter_status.service_action_bounds`。历史：v1 夹爪也按 0.05 报错，零样本 M0 最大只超出 0.0244，两种规则下结果相同；v2（2026-11-30 起）检查整个动作块，M2 冒烟（2026-12-03）24 条里有 3 条因为第 5–8 步机械臂超出 0.15–0.19 被判失败，而评估每块只执行第 0–4 步。噪声不受 `execute_steps` 影响，v2 接受的请求在 v3 下得到逐位相同的动作 |
| 并发 | 推理加锁串行 |
| 只用本地权重 | `--checkpoint` 必须是本地目录，服务从不下载 |
| 我们训练的模型 | `--config pi05_robolab_lora`，`--checkpoint` 指向训练输出的步数目录，例如 `outputs/openpi_checkpoints/pi05_robolab_lora/<实验名>/<步数>`。这个配置不在 openpi 里，服务会先从 `scripts/openpi_robolab.py` 把它注册进 openpi 的配置表，和训练时的做法一样。检查点里自带归一化统计 |

**采样噪声（`--noise`）**。π₀.₅ 用流匹配生成动作：每次推理从一份高斯噪声出发，逐步变成动作块。噪声不同，动作就略有不同。

- `--noise seeded`（默认，2026-11-25 起）：服务用观测内容算出这次请求的噪声。具体是把方案名、`--noise-seed`、tick、指令、8 维状态和两路图像（模型实际收到的像素）一起做 SHA-256，用它作随机数种子，生成形状为（动作块长度, 动作维度）的标准正态噪声，`pi05_libero` 是 (10, 32)，再传给 openpi 的 `Policy.infer(..., noise=...)`。同一个观测永远得到同一份噪声，和请求到达的先后、服务是否重启都无关。想换一组同样可复现的噪声，改 `--noise-seed`。
- `--noise policy`：交给 openpi 自己抽噪声：服务启动时有一个固定的种子，每处理一个请求往后切一份，所以噪声取决于这是第几个请求；多个评估进程并发时，顺序每次都不同。旧布局的零样本 M0（2026-11-18、11-20）就是这样跑的。
- 服务的 `/health` 会报告 `noise`（模式、方案、种子、形状），评估把它记进每条 `result.json` 的 `policy.adapter_status.service_noise`；固定噪声时，每次请求的 `noise_key`（前 16 位十六进制）会写进 `--request-log`。
- 噪声固定只保证模型每次拿到相同的输入。整条轨迹能否逐字节复现，还要看显卡上的计算是否确定，以评估的 `--recheck` 结果为准。

**确定性计算（`--deterministic`，默认打开，2026-11-30 起）**：
- 原因：XLA 编译模型时默认做“自动调优”，把几种 GPU 计算方法实际跑一遍、留下最快的。计时有波动，不同进程可能选中不同的方法，bfloat16 的舍入就不同。
- 2026-11-30 用 `probe_bs32` 和冒烟测试的 26 个真实观测实测：
  - 默认设置下，同一进程内复跑一致；但服务重启后，同一请求（噪声编号相同）的动作最多差 0.007。
  - 加上 `XLA_FLAGS=--xla_gpu_deterministic_ops=true` 后，两个进程的输出逐位相同。
  - 代价是每次推理从约 76 ms 变成约 128 ms（实验室电脑，RTX 6000 Ada）；预热反而从 16 s 缩短到 5 s。
- 服务在 JAX 启动前把这个参数加进 `XLA_FLAGS`。如果 `XLA_FLAGS` 里已经设了 `xla_gpu_deterministic_ops`，服务拒绝启动，以免记录的设置和实际不一致。`--no-deterministic` 保留自动调优：更快，但重启后不能逐位复现。
- `/health` 和就绪日志里的 `compute`（`xla_deterministic_ops`、`xla_flags`）写明用的是哪种设置；评估把它记进每条结果的 `policy.adapter_status.service_compute`。
- 只保证同一台电脑、同一套软件（驱动、JAX 版本）上可复现；换显卡或升级软件后，结果可能不同。

## 测试与边界

```bash
bash scripts/test_engine.sh
bash scripts/launch.sh --policy-test
bash scripts/launch.sh --doctor
```

证据保存在 `evidence/`。`vla-pipeline-result.json` 明确记录 `real_vla_tested=false`、`weights_downloaded=false`。真实 VLA 的张量加载、输出质量、真实抓取表现以及本机 8 GB 的量化适配仍未验证。
