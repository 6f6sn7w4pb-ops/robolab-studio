# 新实验室电脑：实际情况、问题和绕法（2026-11-27 起）

更新：2026-11-30。

2026-11-27 起，项目在新实验室电脑上继续，旧电脑（WSL Ubuntu 22.04）不再使用。本文记录以下内容，给以后在这台电脑上工作的人和新对话看：
- 新电脑和 [REGENERATE.md](REGENERATE.md)、[INSTALL.md](../INSTALL.md) 不一样的地方；
- 遇到的问题和绕法；
- 重新生成的结果。

用到的三个小工具在 [scripts/lab_pc/](../../scripts/lab_pc/)。

这台电脑上的详细进度记录在 `~/VLA/lab_logs/PROGRESS.md`，日志在 `~/VLA/lab_logs/<日期>/`。它们不在仓库里，里面有本机路径。

---

## 1. 电脑

| 项目 | 情况 |
| --- | --- |
| 系统 | **原生 Ubuntu 20.04.6**，不是 WSL。内核 5.15 generic，**不是实时内核** |
| 显卡 | RTX 6000 Ada 48 GB，驱动 570.133.20 / CUDA 12.8 |
| CPU / 内存 | Xeon w5-2445，20 线程，支持 AVX-512 / 62 GiB |
| 磁盘 | 系统盘剩余不多（约 86 GB）。项目全部放在一块 1 TB 数据盘上（ext4，用户已写进 `/etc/fstab`，开机自动挂载），`~/VLA` 是指向它的链接 |
| 网络 | 只有 Wi-Fi 能上外网，约 1.5 MB/s。下 12 GB 的权重要 2 小时左右 |
| 访问 | 用户从自己的电脑通过 VS Code 远程 SSH 连进来 |
| glibc / 系统 Python | 2.31 / 3.8（旧电脑是 2.35 / 3.10） |

**这是一个多人共用的 Linux 账号**：
- `~/.bashrc` 加载 ROS 2 Foxy，设置了 `PYTHONPATH`、`LD_PRELOAD`、`LD_LIBRARY_PATH`。
- `~/.pip/pip.conf` 和 `~/.config/pip/pip.conf` 是别人的：关掉了缓存，还配了一个已经解析不了的下载源。
- 全局 git 身份、gh 登录、git 的 store 凭据都不是这个仓库用的。

规则：
- 不改 `~/.bashrc` 和全局配置，不用别人的凭据。
- 我们的终端都用环境文件（第 3 节）绕开这些设置。
- 跑长任务前，先用 `nvidia-smi` 看显卡有没有别人在用。

## 2. 目录布局（用户 2026-11-27 定：全部放进 ~/VLA）

| 内容 | 位置 |
| --- | --- |
| 本仓库 | `~/VLA/robolab-studio`（仿真环境 `.venv-sim` 是 Python 3.10.22；界面环境 `.venv` 装的是 PySide6 6.8.3） |
| openpi | `~/VLA/openpi`（提交 215abfb；环境 `.venv` 是 Python 3.11.18，约 7.7 GB） |
| uv 0.13.9 | `~/VLA/tools/uv/` |
| uv 装的 Python（3.10.22、3.11） | `~/VLA/tools/python/` |
| `python3` 链接（指向 uv 的 3.10.22） | `~/VLA/tools/shims/python3` |
| 环境文件 | `~/VLA/robolab_env.sh`（内容与 [scripts/lab_pc/robolab_env.sh](../../scripts/lab_pc/robolab_env.sh) 相同） |
| 缓存：uv、pip、Hugging Face、JAX、openpi 权重 | `~/VLA/cache/`。`~/.cache/jax` 是指向 `~/VLA/cache/jax` 的链接，因为 openpi 的 `train.py` 把 JAX 缓存路径写死成了 `~/.cache/jax` |
| `pi05_base` 权重 | `~/VLA/cache/openpi/openpi-assets/checkpoints/pi05_base/params`（11.59 GiB） |
| 日志和进度记录 | `~/VLA/lab_logs/` |
| GitHub 令牌 | `~/VLA/.secrets/robolab_github_token`（权限 600，第 9 节） |

REGENERATE.md 和 LAB_STAGE_HANDOFF.md 里的 `~/projects/robolab-studio`、`~/projects/openpi`、`~/lab_logs`，在这台电脑上分别对应 `~/VLA/robolab-studio`、`~/VLA/openpi`、`~/VLA/lab_logs`。

## 3. 环境文件：每个终端先 `source ~/VLA/robolab_env.sh`

跑 RoboLab 或 openpi 的每个终端，都要先执行这一句。它只影响当前终端，对其他终端和别的使用者没有影响。它做这些事：

| 设置 | 为什么 |
| --- | --- |
| 去掉 `PYTHONPATH`、`LD_PRELOAD`、`LD_LIBRARY_PATH`、`VIRTUAL_ENV` | ROS 2 Foxy 带进来的 Python 3.8 包和库，会干扰我们的 3.10 / 3.11 环境 |
| `PIP_CONFIG_FILE=/dev/null` | 不读别人的 pip 配置。否则每个包都要向失效的源重试 5 次，而且不用缓存 |
| PATH 最前面加 `~/VLA/tools/uv` 和 `~/VLA/tools/shims` | 用 uv 0.13.9，并让 `python3` 是 3.10.22（原因见第 5 节第 1 条） |
| uv、pip、Hugging Face、openpi 的缓存都指向 `~/VLA/cache` | 不占系统盘 |
| `OPENPI_ROOT=~/VLA/openpi` | `scripts/openpi_robolab.py` 默认找旧电脑上的 `~/projects/openpi` |
| `JE_ARROW_MALLOC_CONF=background_thread:false` | pyarrow 段错误的绕法之一（第 5 节第 4 条） |
| `HF_LEROBOT_HOME=~/VLA/robolab-studio/outputs/lerobot`、`HF_HUB_OFFLINE=1` | 和 LAB_STAGE_HANDOFF 第 7 节的要求一致 |
| 令牌文件存在时设置 `GH_TOKEN` | 让 gh 用用户给这个仓库的令牌（第 9 节） |

`python3` 链接的建法：先 `source` 环境文件，再运行

```bash
uv python install 3.10
mkdir -p ~/VLA/tools/shims
ln -s "$(uv python find --system 3.10)" ~/VLA/tools/shims/python3
```

## 4. 安装：和 REGENERATE.md 不同的地方

REGENERATE.md 第 1 节已按这里的结果改过。

1. **系统包**：
   - INSTALL.md 列的系统包里，20.04 只缺 `libglfw3`，用户用 sudo 装上了。
   - `libxcb-cursor0` 在 20.04 上有。
   - 默认 apt 源里没有 `python3.10`、`python3.10-venv`、`python3.10-dev`。deadsnakes PPA 的 focal 源是空的，也装不了。所以 Python 3.10 用 uv 装。
2. **仿真环境和界面环境**：先 `source` 环境文件，并建好 `python3` 链接，再运行

   ```bash
   cd ~/VLA/robolab-studio
   ROBOLAB_BOOTSTRAP_PYTHON="$(uv python find --system 3.10)" bash scripts/bootstrap_sim.sh --create-isolated-env
   ROBOLAB_GUI_PYTHON="$(uv python find --system 3.10)" bash scripts/setup.sh
   ```

   - **`--create-isolated-env` 必须加**，不加的话脚本只打印提示就退出。
   - **`--system` 必须加**。在有 `.venv` 的目录里，`uv python find 3.10` 会找到项目的虚拟环境，而不是 uv 装的 Python。
   - **界面环境也要指定 3.10**。`setup.sh` 默认用系统的 `python3`，也就是 3.8，而 PySide6 6.8.3 的包要求 Python 3.9 以上。
   - **`bootstrap_sim.sh` 的最后一步用 PATH 里的 `python3` 运行 `configure_runtime.py`**，这一步需要 3.9 以上（第 5 节第 1 条）。如果当时还是系统的 3.8，脚本会在这一步报错，但 `.venv-sim` 已经建好；这时建好 `python3` 链接，再补跑这一步即可：

     ```bash
     python3 scripts/configure_runtime.py --backend-python "$PWD/.venv-sim/bin/python" --libero-root "$PWD/third_party/LIBERO"
     ```

3. **openpi**：
   - 克隆到 `~/VLA/openpi`，提交和子模块与 REGENERATE.md 相同。
   - `GIT_LFS_SKIP_SMUDGE=1 uv sync` 和 `uv pip install -e .` 一次成功，没有遇到 CMake 兼容问题（系统的 cmake 是 4.2.1；openpi 的依赖里自带 cmake 4.0.2，装进了它的 `.venv`）。
   - jax / jaxlib 0.5.3、flax 0.10.2、torch 2.7.1；JAX 能看到 `CudaDevice(id=0)`。
4. **验收**：
   - `--doctor` ready；
   - 后端测试 125 项通过、3 项跳过（902eff6）；合并 PR #14–#16 之后是 143 项通过、3 项跳过（a5406af）；
   - P1 离屏渲染通过；
   - 界面单元测试 14 项通过；
   - `--smoke` 通过。

## 5. 遇到的问题和绕法

| # | 现象 | 原因 | 绕法 |
| --- | --- | --- | --- |
| 1 | `bootstrap_sim.sh` 最后一步报 `AttributeError: 'PosixPath' object has no attribute 'is_relative_to'` | `configure_runtime.py` 用到 Python 3.9 才有的 `Path.is_relative_to`，而 PATH 里的 `python3` 是系统的 3.8 | 环境文件把 `~/VLA/tools/shims`（`python3` 指向 uv 的 3.10.22）放到 PATH 最前面，和旧电脑一样；用户 2026-11-29 选的方案。不改脚本 |
| 2 | pip 每个包都重试 5 次，而且不缓存 | 别人的 pip 配置 | `PIP_CONFIG_FILE=/dev/null` |
| 3 | 可能加载到 ROS 的 Python 3.8 包或库 | `~/.bashrc` 里的 ROS 环境变量 | 环境文件 `unset` 这几个变量 |
| 4 | `scripts/openpi_robolab.py norm-stats` 和 `train` 一启动就段错误（退出码 139，没有任何输出） | 用 gdb 定位：先 `import openpi.training.config`、后加载 lerobot 数据集（pyarrow 20.0.0）时，libarrow 新建线程就崩。先是 jemalloc 的后台线程，关掉它以后，又轮到 Arrow 的线程池。旧电脑（glibc 2.35）没有这个问题。`ARROW_DEFAULT_MEMORY_POOL=system` 没用 | 两条一起用：① 环境文件设 `JE_ARROW_MALLOC_CONF=background_thread:false`；② 用 [scripts/lab_pc/run_openpi_robolab.py](../../scripts/lab_pc/run_openpi_robolab.py) 启动，它先加载 pyarrow，再运行 `openpi_robolab.py`，参数原样传递。不改 openpi、pyarrow 和仓库代码。桥接服务 `serve_openpi_bridge.py` 直接运行没有段错误 |
| 5 | `openpi_robolab.py` 找不到 openpi | 默认路径是 `~/projects/openpi` | 环境文件设 `OPENPI_ROOT` |
| 6 | 长时间的下载或训练，在 Claude Code 会话结束时被停掉（`pi05_base` 第一次下载就这样断了） | Claude Code 会停掉它启动的后台命令 | 长任务用 `setsid nohup <命令> > <日志> 2>&1 &` 脱离会话运行，把 PID 记到文件里 |
| 7 | openpi 的 `maybe_download` 中断后要从头下载 | 它不支持续传 | [scripts/lab_pc/resume_download_pi05_base.py](../../scripts/lab_pc/resume_download_pi05_base.py)：逐个文件续传，用 GCS 的 MD5 校验；多段拼接的大文件只有 CRC32C，就用 CRC32C 校验。全部下完后，改名成 openpi 的缓存路径，再用 `maybe_download` 确认 openpi 直接使用这份缓存 |

第 4 条在 Ubuntu 20.04 上的命令形式（在仓库根目录、`source` 环境文件之后运行）：

```bash
PY=$OPENPI_ROOT/.venv/bin/python
$PY scripts/lab_pc/run_openpi_robolab.py norm-stats
XLA_PYTHON_CLIENT_PREALLOCATE=false $PY scripts/lab_pc/run_openpi_robolab.py train --batch-size 32 --steps 300 --exp-name probe_bs32 --measure outputs/openpi_probe/bs32.json
```

LeRobot 转换（`convert_p4_to_lerobot.py`）不需要这样，直接用 `$PY` 运行。

## 6. 指纹核对和用户的决定

REGENERATE.md 第 2 节第 2 步要求：如果物理过程不一致，就停下来报告。本机结果确实不一致：

- **默认设置生成的 `outputs/p4d_lab`**：结论是 `physics_differs`。
  - 204 条里有 195 条物理过程和参照指纹（笔记本生成）完全一致。
  - 另外 9 条从第 14–38 步开始出现差别。
  - 图像全部不同，共 90,576 张。图像不同是正常的，换显卡就会这样。
- **对照实验**：关掉 NumPy 的 AVX-512 调度（`NPY_DISABLE_CPU_FEATURES=AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL`），并把 OpenBLAS 内核固定为 Haswell（`OPENBLAS_CORETYPE=Haswell`），重新生成一遍。结果物理 **0/204** 一致，全部从第 0 步就不同。
- **结论**：
  - AVX-512 不是原因，参照数据本身也是在 AVX-512 一类的计算路径上生成的。
  - 物理结果对 CPU 的数学计算路径极其敏感，以后**保持默认设置**。
  - 剩下的嫌疑是 glibc 的数学库（2.31 和 2.35 的差别），**没有验证**。要验证，可以在 Ubuntu 22.04 的 Docker 容器里生成一遍再比较。
- **用户 2026-11-29 的决定（选项 ②）**：按 [PROJECT_REPORT.md](../PROJECT_REPORT.md) 15.3 节，以本机默认设置生成的 `outputs/p4d_lab` 为准，论文里记为实验室版本，并重跑规则教师评估作为新参照（第 7 节）。
- 实验用的数据集，经用户同意已经删除；两次核对的报告保留在本机日志里。
- 后面几步的数据，和笔记本的数据是一致的：
  - 导出的 `norm_stats.json` 和笔记本**逐字节相同**。物理不同的 9 条里，有 2 条在训练集，但动作统计一位不差。
  - LeRobot 转换后，53,280 张图和本机导出的 HDF5 逐像素一致。

## 7. 重新生成的结果（和旧电脑对照）

| 步骤 | 旧电脑（WSL 22.04） | 新电脑（20.04） |
| --- | --- | --- |
| P4-D 数据集（4 进程） | 204/204 通过，30 分钟 | 204/204 通过，gate 全部为 true，20 分钟；数据集本身 5.1 GB，加上导出共 11 GB |
| 指纹核对 | 物理一致，图像不同 | 物理 195/204 一致，图像不同（第 6 节） |
| 导出训练文件 | 4 个 HDF5 共 5.96 GB，约 20 分钟 | 200 条示范 / 44,400 步，4 个 HDF5 共 5.82 GB，19 分钟；`norm_stats.json` 与笔记本逐字节相同 |
| LeRobot 转换 | 120 条 / 26,640 帧，2.72 GB | 120 条 / 26,640 帧，53,280 张图逐像素一致，2.65 GB |
| `pi05_base` 下载 | 22.5 分钟 | 约 2 小时（Wi-Fi）；20 个文件都和 GCS 的 MD5/CRC32C 一致，11.59 GiB |
| openpi `norm-stats` | — | 105 秒 |
| `probe_bs32` 训练（300 步） | 每步 5.43 s，第一步 118 s，JAX 显存峰值 23.3 GiB，损失 0.080 → 0.019，30 分钟 | 每步 5.10 s，第一步 93.8 s，JAX 显存峰值 23.06 GiB（nvidia-smi 最高 33.7 GB），损失 0.0803 → 0.0193，28.4 分钟；检查点 9.56 GB |
| 规则教师评估 | 64/64（旧电脑） | `outputs/lab_eval_teacher`：64/64 成功，0 错误，和数据集逐帧比对 68/68 一致，阻挡对照 4/4 检出碰撞，复跑一致，3.5 分钟 |
| 规则教师评估，扩展场景 + 防滚 | 240/240（笔记本，[P5B_REPORT.md](../P5B_REPORT.md)） | `outputs/lab_eval_teacher_extended`：240/240 成功，0 错误，对照 4/4，复跑一致，10.4 分钟 |
| 腕部相机研究 | 11-25 | 8 列几何间隙完全一致，画面指标最多差 0.024（[WRIST_MOUNT_SPEC.md](../WRIST_MOUNT_SPEC.md) 第 8 节），19 分钟 |

以后在这台电脑上做评估，以这两次规则教师评估为参照。

## 8. 冒烟测试（2026-11-29，main a5406af）

做法见 [PROGRESS.md](PROGRESS.md) 开头“当前状态”的第 (3) 条。检查点用本机的 `probe_bs32/299`，目的只是确认链路能通。

- 桥接服务 `serve_openpi_bridge.py --config pi05_robolab_lora --checkpoint .../probe_bs32/299` 直接运行，没有段错误。加载 9.2 秒，预热 16.7 秒。
- 服务就绪时打印的噪声设置是 `{"mode": "seeded", "scheme": "robolab-openpi-noise-v1", "seed": 0, "shape": [10, 32]}`。三次运行的 `adapter_status.service_noise` 都和它相同。
- `eval_config.json` 的 `image_encoding` 是 png。
- `summary.json` 的 `recheck_identical` 为 true（这次只复跑了粗端那一条，逐字节一致）。
- 服务统计：14 次请求，11 次预测，3 次 `action_out_of_range`，平均推理 96 ms。
- **两条都因为夹爪那一维超出 [−1, 1] 达到 0.05 以上，被判为策略错误而提前结束**：
  - 粗端：第 5 个 tick，夹爪输出 −1.0945；
  - 细端：第 45 个 tick，夹爪输出 −1.0554。

  这是只训练了 300 步的模型，夹爪输出还不稳。零样本 `pi05_libero` 最大只超出 0.0244。
- **用户 2026-11-30 决定**：夹爪一维总是裁剪到 ±1，机械臂 6 维保持 0.05（`robolab-action-bounds-v2`）。
  - robosuite 1.4.1 的 `PandaGripper.format_action` 只用 `np.sign(action)`：−1.0945 和 −1.0 在仿真里效果完全相同（已实测，也加了单元测试）。
  - openpi 官方 LIBERO 客户端把动作直接交给 robosuite，不检查范围，效果和这条规则一样。
  - 细端那次报错出在动作块第 7 步，而评估每块只执行前 5 步，所以那个动作根本不会被执行。
  - 规则写在 [VLA_INTEGRATION.md](../VLA_INTEGRATION.md)，评估结果里记在 `adapter_status.service_action_bounds`。

### 8.1 新规则下重跑（2026-11-30，提交 46ec306）

命令和上面相同，输出在 `outputs/lab_smoke_probe_bs32_v2`。服务加载 8.4 秒，预热 16.6 秒，评估用时 55 秒。

- 服务就绪日志里有 `"action_bounds": {"scheme": "robolab-action-bounds-v2", "arm_tolerance": 0.05, "gripper": "clip", "gripper_warn_excess": 0.5}`。两条的 `adapter_status.service_action_bounds` 和它相同。
- **两条都跑满 222 步**，每条 45 次查询，0 条策略错误。`recheck_identical` 为 true，`code_commit.dirty` 为 false。
- 成功 0/2。这在意料之中，只训练了 300 步的模型，这次只确认链路能通。
- 服务统计：135 次请求（2 条各 45 次，加复跑 45 次），0 次错误。84 次响应里共裁剪 677 个数值，**全部是夹爪**；机械臂的最大超出是 0；夹爪最大超出 0.432，没有达到 0.5 的计数线；平均推理 75 ms。
- 按旧规则（v1），这 135 次请求里有 11 次会报错（夹爪超出 0.05 以上），这两条都会提前结束。
- **另一个发现：服务重启后，模型输出不是逐位相同的。**
  - 两次运行第 0 步的请求，噪声编号相同（`24a2f5af274a90cb`），说明送进模型的图像、状态、指令和噪声完全一样，但输出的动作差了约 0.001。这正好是 bfloat16 在这个数值附近的一个最小刻度，所以之后的轨迹也不同。
  - 同一个服务进程里复跑是逐字节一致的（`recheck_identical`），差别只出现在重启之间，估计是 XLA 每次启动选的 GPU 计算方法不同。这和裁剪规则无关：裁剪只改超出范围的夹爪值。
  - 影响：一次正式评估中途重启服务（比如 `--resume`），重启后的条目会和不重启时略有不同。
  - **2026-11-30 已解决**：原因是 XLA 的自动调优每次启动可能选不同的 GPU 计算方法。
    - 实测：26 个真实观测，每种设置 2 个独立进程；脚本和结果在本机 `~/VLA/lab_logs/2026-11-30/xla_determinism/`。
    - 结果：默认设置下两个进程 26/26 不同（最大差 0.0068）；`--xla_gpu_deterministic_ops=true` 和关掉自动调优这两种设置，都能做到逐位相同，推理约 128–130 ms，默认约 76 ms。
    - 用户决定桥接服务默认加 `--xla_gpu_deterministic_ops=true`（`--deterministic`），见 [VLA_INTEGRATION.md](../VLA_INTEGRATION.md)。

### 8.2 确定性设置下、重启服务前后各跑一次（2026-11-30，提交 832b072）

服务启动 → 评估 → 停服务，连做两次，输出分别在 `outputs/lab_smoke_probe_bs32_v3a` 和 `_v3b`，命令和上面相同。

- 两次的就绪日志都是 `"compute": {"xla_deterministic_ops": true, "xla_flags": "--xla_gpu_deterministic_ops=true"}`，每条结果的 `adapter_status.service_compute` 也和它相同。
- **两次完全相同**：
  - 2 条评估和 1 条复跑的 `trace.jsonl`、`result.json`、全部关键帧图片逐字节相同；
  - 135 次请求的记录除了时间戳和耗时以外逐项相同。
- 每次都是：2 条跑满 222 步，0 错误，`recheck_identical` 为 true。共裁剪 642 个数值，全是夹爪，夹爪最大超出 0.446，机械臂 0。
- 服务加载 8.2 秒，预热 5.2 秒（以前是 16.6 秒）；平均推理 124–126 ms（以前约 75 ms）。评估用时 55–60 秒，和以前差不多；这里只有 1 个评估进程，推理慢一点不明显。
- 这次的动作和 8.1 节（默认设置）不同，这在意料之中：确定性模式用的是另一组 GPU 计算方法。以后正式评估都在确定性模式下做，结果之间可以直接比较。

## 9. GitHub 推送

这台电脑上原有的 gh 登录对本仓库只有只读权限，全局的 git 身份和凭据也不是这个仓库用的。2026-11-29 起这样配置，全局设置都没有改：

- **令牌**：用户的细粒度令牌，只对本仓库有效，权限是 Contents 读写、Pull requests 读写。存在 `~/VLA/.secrets/robolab_github_token`，权限 600。
  - 2026-11-30 时 Pull requests 起初只有读权限，开 PR 返回 403；用户在 GitHub 上改成读写后就可以了。
- **仓库的 `.git/config`（只对本仓库）**：
  - 先清掉全局的 store 凭据，再从令牌文件读：

    ```
    credential.helper =
    credential.helper = !f() { test "$1" = get || exit 0; echo username=x-access-token; echo "password=$(cat ~/VLA/.secrets/robolab_github_token)"; }; f
    ```

  - `user.name` 和 `user.email` 设成和仓库历史一致的提交身份。
- **gh**：环境文件设置 `GH_TOKEN`。
- **规则照旧**：推送和开 PR 前先问用户；合并由用户在网页上用 “Create a merge commit” 完成。
