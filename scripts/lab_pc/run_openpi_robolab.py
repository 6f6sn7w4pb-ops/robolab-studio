"""先加载 pyarrow，再运行 scripts/openpi_robolab.py（参数原样传递）。

用法（先 source scripts/lab_pc/robolab_env.sh，在仓库根目录下）：
    $OPENPI_ROOT/.venv/bin/python scripts/lab_pc/run_openpi_robolab.py norm-stats
    $OPENPI_ROOT/.venv/bin/python scripts/lab_pc/run_openpi_robolab.py train --batch-size 32 --steps 300 ...

原因（2026-11-29 在新实验室电脑上用 gdb 定位）：在 Ubuntu 20.04（glibc 2.31）上，先加载 openpi 的库、
后加载 pyarrow 20.0.0，pyarrow 新建线程时会段错误（先是 jemalloc 后台线程，关掉后是 libarrow 的线程池），
进程退出码 139，没有任何输出。旧电脑（glibc 2.35）上没有这个问题。先加载 pyarrow 就不会崩。
不改 openpi、pyarrow 和 openpi_robolab.py。
"""
import pathlib
import runpy
import sys

import pyarrow  # noqa: F401  必须在 openpi / jax / torch 之前加载
import pyarrow.dataset  # noqa: F401

SCRIPT = pathlib.Path(__file__).resolve().parent.parent/'openpi_robolab.py'
sys.argv = [str(SCRIPT), *sys.argv[1:]]
sys.path.insert(0, str(SCRIPT.parent))  # 和直接运行脚本时一样
runpy.run_path(str(SCRIPT), run_name='__main__')
