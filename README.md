# legacy_mineru_merge

老版本 MinerU（magic_pdf 1.3.10 + 专属模型权重）文档解析 + VLM 页内/跨页合并流水线，提供 HTTP 服务对外调用。

> 与 `doc_operation`（新版 MinerU 3.1.15）完全独立。

## 功能

- **解析**：magic_pdf 老版本 + 专属模型权重（下载见下文）
- **页内合并**：VLM（Qwen3.6-27B）判断图表/表格 + 表头合并，优化 prompt + 结构化输出
- **跨页合并**：跨页图表检测 + 拼接，VLM 输入图缩小适配上下文
- **导出**：Markdown / 画框 PDF / Layout JSON
- **服务**：常驻 worker 进程（模型加载一次）+ 动态 batch 解析 + 日志
- **client**：单文件 / 文件夹批量，自动保存全套产物

## 环境

- conda env：`mineru`（torch 2.9.0+cu128, transformers 4.51.3, magic_pdf 1.3.10, fastapi）
- 模型权重：见下方「模型下载」章节
- VLM：项目 `.env`（`VLM_BASE_URL` / `VLM_MODEL` / `VLM_API_KEY`）

## 模型下载（老版本 MinerU 专属权重）

huggingface.co 官方在国内常被阻断，`download_models.py` 通过 hf-mirror 镜像下载，支持断点续传：

```bash
python download_models.py
# 默认下载目录见脚本内 DEFAULT_DEST；可用 -o 指定其他目录
```

下载完成后，把 `~/magic-pdf.json` 的 `models-dir` 指向模型根目录下的 `mineru_old_version_models`：

```json
{ "models-dir": "<模型根目录>/mineru_old_version_models" }
```

## 命令行完整流水线

```bash
# 单 PDF
bash full_pipeline.sh input.pdf /output_dir

# 文件夹批量（每个 PDF 一个子文件夹）
bash full_pipeline.sh /pdf_folder /output_dir
```

输出结构：

```
/output_dir/
└── {文档名}/          # 去扩展名
    └── auto/
        ├── {文档名}_middle.json / content_list.json / model.json / md / layout.pdf / spans.pdf / origin.pdf
        ├── {文档名}_middle_layout.json / _confirmed.md / _confirmed.pdf
        ├── images/  confirmed_images/  debug_vlm_annotated/  debug_cross_page/
```

## HTTP 服务

```bash
bash start.sh            # 0.0.0.0:8001（mineru 环境，常驻 worker + 动态 batch）
```

| 接口 | 用途 |
|---|---|
| `POST /api/v1/tasks` | 上传 PDF（multipart `file=`） |
| `GET /api/v1/tasks/{id}` | 轮询状态 |
| `GET /api/v1/tasks/{id}/result` | 返回**所有文件**（文本 `content` + 二进制 `content_base64`） |
| `GET /api/v1/tasks/{id}/download/{path}` | 下载单个文件 |
| `GET /healthz` | 健康检查 |

### 服务配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8001` | 监听 |
| `GPU` | `4` | 解析用 GPU |
| `BATCH_MAX_SIZE` | `4` | 动态攒 batch 上限（个 PDF） |
| `BATCH_MAX_WAIT` | `5.0` | 攒 batch 等待秒数 |
| `TASK_TTL_HOURS` | `24` | 定时清理：任务保留小时数（`0`=禁用） |
| `DELETE_AFTER_FETCH` | `false` | 取回即删：client 调 result 后立即删除任务 |
| `MAX_QUEUE` | `10` | 排队上限 |
| `PRELOAD_MODEL` | `false` | 模型加载模式：`true`=启动预加载（首任务快，启动慢~10-30s），`false`=懒加载 |

## 客户端

```bash
# 单个 PDF（自动提交→轮询→保存）
python client.py doc.pdf --output /save/dir

# 文件夹批量（分批：每批 --batch-size 个，处理完拿结果再传下一批）
python client.py /path/to/pdf_folder --output /save/dir
python client.py /path/to/pdf_folder --output /save/dir --batch-size 8

# 其他机器（拷贝 client.py + pip install requests）
python client.py doc.pdf --output /save/dir --url http://10.154.24.43:8001
```

保存结构：`/save/dir/{文档名}/auto/`（与命令行一致）。

## 日志

- `logs/service.log`：服务操作记录（提交/状态/结果/下载）
- `logs/worker.log`：worker 进程日志
- `{task_dir}/task.log`：每任务操作记录

## 依赖

见 `requirements.txt`（带版本号）。安装说明在文件头。

其他前置：
- 系统需 `poppler`（pdf2image 用）
- 模型权重下载见上文
- `~/magic-pdf.json` 配置 `models-dir` 指向模型根目录
