#!/usr/bin/env python
"""
下载老版本 MinerU 的 BioMiner 专属模型权重（jiaxianustc/BioMiner-MinerU-Model）。

通过 hf-mirror.com 镜像下载（huggingface.co 官方在国内常被阻断）。
支持断点续传（已存在的文件跳过；半截的 .part 重下）。

用法:
  python download_biominer.py                       # 默认下载到 /home/xq/rag/models/BioMiner-MinerU-Model
  python download_biominer.py --output /custom/dir

下载完成后，模型目录结构与 ~/magic-pdf.json 的 models-dir 对应:
  <output>/mineru_old_version_models/
      Layout/YOLO/  MFD/YOLO/  MFR/unimernet_hf_small_2503/  OCR/paddleocr_torch/
"""
import argparse
import sys
from pathlib import Path

import requests

REPO = "jiaxianustc/BioMiner-MinerU-Model"
DEFAULT_DEST = "/home/xq/rag/models/BioMiner-MinerU-Model"
API = f"https://hf-mirror.com/api/models/{REPO}"
BASE = f"https://hf-mirror.com/{REPO}/resolve/main"


def main():
    parser = argparse.ArgumentParser(description="下载 BioMiner 老版本 MinerU 模型权重")
    parser.add_argument("-o", "--output", default=DEFAULT_DEST,
                        help=f"下载目标目录 (默认 {DEFAULT_DEST})")
    args = parser.parse_args()

    dest = Path(args.output)
    print(f"目标目录: {dest}", flush=True)

    # 1. 获取仓库文件列表
    r = requests.get(API, timeout=30)
    r.raise_for_status()
    files = [s["rfilename"] for s in r.json().get("siblings", []) if not s["rfilename"].endswith("/")]
    print(f"共 {len(files)} 个文件", flush=True)

    ok = fail = 0
    for i, f in enumerate(files, 1):
        target = dest / f
        if target.exists() and target.stat().st_size > 0:
            print(f"[{i}/{len(files)}] 跳过(已存在) {f}", flush=True)
            ok += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE}/{f}"
        print(f"[{i}/{len(files)}] 下载 {f}", flush=True)
        try:
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                tmp.rename(target)
            ok += 1
            print(f"    完成 ({target.stat().st_size / 1024 / 1024:.1f} MB)", flush=True)
        except Exception as e:
            fail += 1
            print(f"    失败: {e}", flush=True)

    print(f"完成: 成功 {ok}, 失败 {fail}", flush=True)
    if fail:
        print("部分文件下载失败，请重跑本脚本续传（已成功的会跳过）", flush=True)
        sys.exit(1)
    print(f"\n模型已下载到: {dest}", flush=True)
    print("magic_pdf.json 的 models-dir 应指向: "
          f"{dest}/mineru_old_version_models", flush=True)


if __name__ == "__main__":
    main()
