"""断点续传下载 pi05_base 的 params（2026-11-29）。

openpi 自己的 download.maybe_download 不支持续传，中断后要从头下载。这个脚本：
  1. 列出 gs://openpi-assets/checkpoints/pi05_base/params 下每个文件的大小和校验值（MD5；多段拼接的大文件只有 CRC32C）；
  2. 已在 <缓存>/openpi-assets/checkpoints/pi05_base/params.partial 里、且大小和校验值都对的文件跳过，其余重新下载；
  3. 全部校验通过后，和 openpi 一样把 params.partial 改名为 params，并调用 openpi 的 _ensure_permissions；
  4. 用 openpi 的 maybe_download 确认它直接使用这份缓存，再按 openpi 的方式下载分词器。
匿名访问（token='anon'），和 openpi 回退到 gcsfs 时一样。

用法（先 source scripts/lab_pc/robolab_env.sh，缓存位置由 OPENPI_DATA_HOME 决定）：
    $OPENPI_ROOT/.venv/bin/python scripts/lab_pc/resume_download_pi05_base.py
下载要几个小时时，用 setsid nohup 脱离终端运行（Claude Code 会话结束时会停掉它启动的后台命令）。
中断后重新运行即可续传。2026-11-29 在新实验室电脑上用它下完（Wi-Fi 约 1.5 MB/s，约 2 小时）。
"""
import base64
import concurrent.futures as cf
import hashlib
import os
import shutil
import threading
import time

import gcsfs
import google_crc32c
from openpi.shared import download

SRC = 'openpi-assets/checkpoints/pi05_base/params'


def log(*parts):
    print(time.strftime('%F %T'), *parts, flush=True)


def md5_b64(path):
    digest = hashlib.md5()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode()


def crc32c_b64(path):
    # GCS 的 crc32c 是 4 字节大端序的 base64；多段拼接的大文件只有它，没有 md5Hash
    checksum = google_crc32c.Checksum()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            checksum.update(chunk)
    return base64.b64encode(checksum.digest()).decode()


def matches(path, meta):
    if not path.exists() or path.stat().st_size != int(meta['size']):
        return False
    if meta.get('md5Hash'):
        return md5_b64(path) == meta['md5Hash']
    return crc32c_b64(path) == meta['crc32c']


def dir_bytes(path):
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) if path.exists() else 0


def main():
    final = (download.get_cache_dir() / SRC).resolve()
    partial = final.with_suffix('.partial')
    log('缓存位置:', final)
    if final.exists():
        log('params 已存在，不需要下载')
    else:
        fs = gcsfs.GCSFileSystem(token='anon')
        remote = {name: info for name, info in fs.find(SRC, detail=True).items() if info.get('type') == 'file'}
        unverifiable = [name for name, info in remote.items() if not (info.get('md5Hash') or info.get('crc32c'))]
        if unverifiable:
            raise SystemExit(f'有 {len(unverifiable)} 个远端文件既没有 MD5 也没有 CRC32C，无法校验: {unverifiable[:3]}')
        log(f'校验方式：{sum(bool(i.get("md5Hash")) for i in remote.values())} 个用 MD5，'
            f'{sum(not i.get("md5Hash") for i in remote.values())} 个用 CRC32C（多段拼接的大文件）')
        total = sum(int(info['size']) for info in remote.values())
        log(f'远端 {len(remote)} 个文件，共 {total / 2**30:.2f} GiB')

        todo = []
        for name, info in remote.items():
            local = partial / name[len(SRC):].lstrip('/')
            if not matches(local, info):
                todo.append((name, local, info))
        have = total - sum(int(info['size']) for _, _, info in todo)
        log(f'已下好并校验通过 {have / 2**30:.2f} GiB；还要下载 {len(todo)} 个文件')

        stop = threading.Event()

        def report():
            while not stop.wait(60):
                log(f'进度：本地 {dir_bytes(partial) / 2**30:.2f} / {total / 2**30:.2f} GiB')

        threading.Thread(target=report, daemon=True).start()

        def fetch(item):
            name, local, info = item
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_name(local.name + '.dl')
            for attempt in range(1, 8):
                try:
                    fs.get_file(name, str(tmp))
                    if matches(tmp, info):
                        os.replace(tmp, local)
                        return name, int(info['size'])
                    log('大小或 MD5 不符，重新下载:', name)
                except Exception as error:  # 网络中断等：等一会儿再试
                    log(f'第 {attempt} 次下载失败 {name}: {error!r}')
                    time.sleep(min(15 * attempt, 120))
            raise RuntimeError(f'多次下载失败: {name}')

        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch, item) for item in sorted(todo, key=lambda t: -int(t[2]['size']))]
            for future in cf.as_completed(futures):
                name, size = future.result()
                log(f'完成 {name[len(SRC):]} ({size / 2**20:.1f} MiB)')
        stop.set()

        log('全部下载完，逐个重新核对大小和 MD5 ...')
        bad = [name for name, info in remote.items() if not matches(partial / name[len(SRC):].lstrip('/'), info)]
        if bad:
            raise SystemExit(f'校验失败 {len(bad)} 个: {bad[:5]}')
        expected = {name[len(SRC):].lstrip('/') for name in remote}
        extra = sorted(str(f.relative_to(partial)) for f in partial.rglob('*') if f.is_file() and str(f.relative_to(partial)) not in expected)
        if extra:
            raise SystemExit(f'本地多出远端没有的文件，先停下检查: {extra[:5]}')
        log(f'{len(remote)} 个文件全部一致，共 {total / 2**30:.2f} GiB')
        shutil.move(partial, final)
        download._ensure_permissions(final)
        log('已改名为', final)

    path = download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params')
    log('openpi 的 maybe_download 返回:', path, '（直接使用缓存）' if path == final else '（意外：路径不同）')
    tokenizer = download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})
    log('分词器:', tokenizer, f'{tokenizer.stat().st_size} 字节')
    log('完成')


if __name__ == '__main__':
    main()
