# RoboLab Studio / openpi 专用的终端环境（新实验室电脑，Ubuntu 20.04，2026-11-27 起）
#
# 用法：拷到 ~/VLA/robolab_env.sh（或直接用仓库里的这份），在要跑 RoboLab 或 openpi 的终端里先执行
#     source ~/VLA/robolab_env.sh
# 只影响当前这个终端：不改 ~/.bashrc，别的终端和这台电脑的其他使用者都不受影响。
# 目录布局和原因见 docs/lab_handover/NEW_LAB_PC.md。

# 1. 去掉 ~/.bashrc 加载 ROS 2 Foxy 时带进来的变量（我们的项目用不到，还会干扰 Python 3.10/3.11）
unset PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH VIRTUAL_ENV

# 1b. 不读这个共享账号里别人的 pip 配置（~/.pip/pip.conf、~/.config/pip/pip.conf）：
#     它们关掉了缓存，还多配了一个已经解析不了的下载源，每个包都要白白重试 5 次
export PIP_CONFIG_FILE=/dev/null

# 2. 工具、Python、缓存、权重都放在 ~/VLA（数据盘）里，不占系统盘
export VLA_ROOT="${VLA_ROOT:-$HOME/VLA}"
export PATH="$VLA_ROOT/tools/uv:$PATH"
# 让 python3 = uv 装的 Python 3.10（和旧电脑 22.04 一样）。系统自带的 3.8 跑不了 configure_runtime.py
# （用到 3.9 的 Path.is_relative_to）。tools/shims/python3 是指向 uv 装的 python3.10 的链接。
export PATH="$VLA_ROOT/tools/shims:$PATH"
export UV_PYTHON_INSTALL_DIR="$VLA_ROOT/tools/python"
export UV_PYTHON_BIN_DIR="$VLA_ROOT/tools/python/bin"
export UV_CACHE_DIR="$VLA_ROOT/cache/uv"
export XDG_CACHE_HOME="$VLA_ROOT/cache"
export PIP_CACHE_DIR="$VLA_ROOT/cache/pip"
export HF_HOME="$VLA_ROOT/cache/huggingface"
export OPENPI_DATA_HOME="$VLA_ROOT/cache/openpi"
# scripts/openpi_robolab.py 默认找 ~/projects/openpi（旧电脑的位置）
export OPENPI_ROOT="$VLA_ROOT/openpi"

# 2b. pyarrow 20.0.0 自带的 jemalloc 后台线程在这台电脑（glibc 2.31）上会段错误：
#     先 import openpi.training.config 再 import lerobot 数据集就崩（scripts/openpi_robolab.py norm-stats/train 都这样）。
#     只关掉这个后台线程（它只负责把空闲内存还给系统），不影响计算结果。
#     光有这一条还不够，还要用 scripts/lab_pc/run_openpi_robolab.py 启动（先加载 pyarrow）。
export JE_ARROW_MALLOC_CONF=background_thread:false

# 3. LeRobot 数据的位置（转换、norm-stats、训练都靠它找数据）；不让 Hugging Face 联网下载
export HF_LEROBOT_HOME="$VLA_ROOT/robolab-studio/outputs/lerobot"
export HF_HUB_OFFLINE=1

# 3b. gh 用用户的细粒度令牌（只对本仓库有权限；令牌文件只有本账号可读，权限 600）。
#     只影响 source 了本文件的终端；这台电脑上其他人的 gh 登录不变。git 推送另在仓库的 .git/config 里配置。
if [ -r "$VLA_ROOT/.secrets/robolab_github_token" ]; then
  export GH_TOKEN="$(cat "$VLA_ROOT/.secrets/robolab_github_token")"
fi

# 4. 数据盘没挂载时提醒（~/VLA 是指向数据盘的链接）
if [ ! -d "$VLA_ROOT/robolab-studio" ]; then
  echo "警告：$VLA_ROOT 下找不到 robolab-studio，数据盘可能没有挂载" >&2
fi
