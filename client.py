#!/usr/bin/env python
"""
老版本 MinerU 文档处理服务客户端（支持单文件/文件夹批量）。

功能:
  1. 上传 PDF（multipart）
  2. 轮询任务直至完成（服务端自动动态攒 batch）
  3. 按 {文档名}/auto/ 结构把全套产物保存到本地

用法:
  单个 PDF:
    python client.py doc.pdf --output /save/dir

  文件夹批量（分批：每批 --batch-size 个，处理完拿到结果再上传下一批）:
    python client.py /path/to/pdf_folder --output /save/dir
    python client.py /path/to/pdf_folder --output /save/dir --batch-size 8

  可选参数:
    --url http://10.154.24.43:8001   # 服务地址
    --timeout 1800                   # 单个任务轮询超时秒数
    --batch-size 4                   # 每批上传数量（默认 4）
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

DEFAULT_URL = 'http://10.154.24.43:8001'


def submit(url, file_path, name):
    files = {'file': (name, open(file_path, 'rb'), 'application/pdf')}
    resp = requests.post(f'{url}/api/v1/tasks', files=files, timeout=60)
    if resp.status_code not in (200, 202):
        raise RuntimeError(f'提交失败 [{resp.status_code}]: {resp.text}')
    return resp.json()['task_id']


def wait(url, task_id, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = requests.get(f'{url}/api/v1/tasks/{task_id}', timeout=30)
        data = resp.json()
        if data['status'] == 'succeeded':
            return data
        if data['status'] == 'failed':
            raise RuntimeError(f"任务失败: {data.get('error')}")
        time.sleep(5)
    raise TimeoutError(f'任务 {timeout}s 内未完成')


def _base_dir(doc_out):
    """从 doc_out（如 .../output/docA.pdf/auto）提取保存前缀 {文档名}/auto（去掉扩展名）。

    服务端 doc_out 是 mineru 默认结构（带 .pdf 后缀），client 保存时用去后缀的文档名。
    """
    parts = [p for p in str(doc_out).replace('\\', '/').split('/') if p]
    if len(parts) >= 2:
        name = parts[-2]                       # 如 docA.pdf
        stem = name.rsplit('.', 1)[0] if '.' in name else name
        return f'{stem}/auto'
    return ''


def save_result(url, task_id, doc_out, save_dir):
    resp = requests.get(f'{url}/api/v1/tasks/{task_id}/result', timeout=120)
    resp.raise_for_status()
    files = resp.json().get('files', [])
    base = _base_dir(doc_out)  # 如 docA.pdf/auto，保持 mineru 默认结构
    saved = []
    for f in files:
        rel = f['path']
        safe = [p for p in rel.replace('\\', '/').split('/') if p and p not in ('.', '..')]
        if base:
            dest = save_dir.joinpath(*base.split('/'), *safe)
        else:
            dest = save_dir.joinpath(*safe)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if 'content' in f:
            # 文本/JSON：直接写内容
            c = f['content']
            if isinstance(c, (dict, list)):
                dest.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding='utf-8')
            else:
                dest.write_text(str(c), encoding='utf-8')
        elif 'content_base64' in f:
            # 二进制（图片/PDF）：base64 解码保存
            import base64
            dest.write_bytes(base64.b64decode(f['content_base64']))
        else:
            # 兜底：经 /download 下载
            fr = requests.get(f'{url}/api/v1/tasks/{task_id}/download/{rel}', timeout=120)
            fr.raise_for_status()
            dest.write_bytes(fr.content)
        saved.append(dest)
    return saved


def process_batch(url, pdfs, save_root, batch_size=4, timeout=1200):
    """分批处理：每批上传 batch_size 个，处理完拿到结果再上传下一批。

    避免一次性提交上千个任务撞服务端队列上限（429），
    并控制同时处理的文档数量。
    """
    save_root = Path(save_root).resolve()
    total = len(pdfs)
    ok = fail = 0
    batch_no = 0
    for start in range(0, total, batch_size):
        batch_no += 1
        batch_pdfs = pdfs[start:start + batch_size]
        print(f'--- 批次 {batch_no}/{ -(-total // batch_size)}: {len(batch_pdfs)} 个 PDF ---')

        # 1. 提交本批（服务端 worker 自动动态攒 batch）
        tasks = []
        for pdf in batch_pdfs:
            task_id = submit(url, str(pdf), pdf.name)
            tasks.append((pdf.name, task_id))
            print(f'  提交 {pdf.name} → {task_id}')

        # 2. 等本批全部处理完，取回结果保存
        for name, task_id in tasks:
            try:
                data = wait(url, task_id, timeout)
                doc_out = data['result']['doc_out']
                saved = save_result(url, task_id, doc_out, save_root)
                print(f'  {name}: 完成，保存 {len(saved)} 个文件')
                ok += 1
            except Exception as e:
                print(f'  {name}: 失败 - {e}', file=sys.stderr)
                fail += 1
        print(f'--- 批次 {batch_no} 完成 ---')
    print(f'全部完成: 成功 {ok} / 失败 {fail}，保存目录 {save_root}')


def main():
    parser = argparse.ArgumentParser(description='老版本 MinerU 文档处理服务客户端（支持批量）')
    parser.add_argument('file', help='PDF 文件 或 包含 PDF 的文件夹')
    parser.add_argument('-o', '--output', default='./parsed_output', help='结果保存目录')
    parser.add_argument('--url', default=DEFAULT_URL, help=f'服务地址 (默认 {DEFAULT_URL})')
    parser.add_argument('--timeout', type=int, default=1200, help='单个任务轮询超时秒数')
    parser.add_argument('--batch-size', type=int, default=4, help='每批上传数量（默认 4）')
    args = parser.parse_args()

    path = Path(args.file)
    if path.is_file():
        pdfs = [path]
    elif path.is_dir():
        pdfs = sorted(path.glob('*.pdf'))
        if not pdfs:
            parser.error(f'文件夹 {path} 下无 PDF 文件')
    else:
        parser.error(f'路径不存在: {path}')

    url = args.url.rstrip('/')
    print(f'共 {len(pdfs)} 个 PDF，每批 {args.batch_size} 个')
    process_batch(url, pdfs, args.output, batch_size=args.batch_size, timeout=args.timeout)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'错误: {e}', file=sys.stderr)
        sys.exit(1)
