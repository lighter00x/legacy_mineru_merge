"""
VLM 调用封装：页内合并 + 跨页合并。

使用 OpenAI 兼容接口（Qwen3.6-27B），统一关闭思考模式（chat_template_kwargs.enable_thinking=False），
强制模型直接输出 JSON。
"""
import logging
import os
import time
from typing import Dict, List, Optional

import requests

from utils import image_to_base64, parse_merge_groups

logger = logging.getLogger(__name__)

# VLM 默认配置（可用 .env / 环境变量覆盖）
DEFAULT_BASE_URL = "http://10.154.24.54:3000/v1"
DEFAULT_MODEL = "Qwen3.6-27B"


def _vlm_config(base_url=None, model_name=None, api_key=None):
    return (
        base_url or os.environ.get("VLM_BASE_URL", DEFAULT_BASE_URL),
        model_name or os.environ.get("VLM_MODEL", DEFAULT_MODEL),
        api_key or os.environ.get("VLM_API_KEY", ""),
    )


# ────────────────────────────────────────────────────────────────
# 页内合并
# ────────────────────────────────────────────────────────────────

def build_intra_prompt(block_infos: list) -> str:
    """构建页内合并 VLM prompt。block_infos 中 index 为块编号（老格式 index 字段）。"""
    lines = []
    for info in block_infos:
        desc = f"  index={info['index']}, type={info['type']}"
        if info.get('text'):
            desc += f', text="{info["text"][:80].replace(chr(10), " ")}"'
        lines.append(desc)
    block_desc = '\n'.join(lines)
    return f"""你是一名文档布局分析专家。当前页面已用检测框划分出不同布局区块，每个区块的右上角标注了对应编号。

任务要求：
1. 观察图片，判断哪些区块属于**同一个表格或图片**，需要合并为一个整体。
2. **必须合并**以下情况（这些都属于同一个表格/图片，不应被拆开）：
   - 表格主体 + 其表头/表结构（Table Schema、表头行、列标题）+ 表题（如“表1”、“Table 1”）
   - 图片/图表主体 + 其图题/标题（如“图1”、“Figure 1”）+ 图注
   - 图表下方以“注：”、“备注”等明确标注开头的脚注文本
   - 被检测框错误拆分的同一张图表/表格碎片（列结构相同、内容连续）
3. **禁止合并**：不要将图表/表格附近的独立段落文本、正文内容、列表项等合并进来。除非该文本明确是表头、表题、图题或脚注。
4. 特别提示：
   - 紧邻表格上方或位于表格内部第一行的**表头/列标题（Table Schema）**，属于该表格主体，必须与表格合并。
   - 紧邻图片/表格的**标题行**（如“表1”、“图1”、“Table 1”、“Figure 1”），属于该图表，必须合并。
   - 若某文本块明显是表格的列名/字段定义（如 ID、Name、Value 等表头），属于该表格，必须合并。
5. 最终仅输出**二维JSON数组**，内层数组存放需要合并的区块编号。
6. 无需合并的独立区块，单独作为只含一个编号的数组。
7. 禁止添加任何解释文字，只返回JSON结果。

页面区块信息：
{block_desc}

示例输出：
- [[1,2,3,4],[5],[6]] → 1、2、3、4号区块合并（如表格+表头+表题+脚注）；5、6号区块独立
- [[1,2],[3],[4]] → 1、2号区块合并（如图表+图题）；3、4号区块独立
- [[1],[2],[3]] → 所有区块均独立
"""


def _intra_json_schema():
    """页内合并结构化输出 schema：二维 int 数组。"""
    return {
        'type': 'array',
        'items': {'type': 'array', 'items': {'type': 'integer'}},
    }


def _cross_json_schema():
    """跨页合并结构化输出 schema：page/index 均为 integer。"""
    return {
        'type': 'object',
        'properties': {
            'has_cross_page_merge': {'type': 'boolean'},
            'merge_groups': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'blocks': {
                            'type': 'array',
                            'items': {
                                'type': 'object',
                                'properties': {
                                    'page': {'type': 'integer'},
                                    'index': {'type': 'integer'},
                                },
                                'required': ['page', 'index'],
                            },
                        },
                    },
                    'required': ['blocks'],
                },
            },
        },
        'required': ['has_cross_page_merge', 'merge_groups'],
    }


def _response_format(schema: dict) -> dict:
    """构造 OpenAI 结构化输出 response_format。"""
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'merge_result',
            'schema': schema,
            'strict': True,
        },
    }


def call_vlm_intra(image, block_infos,
                   base_url=None, model_name=None, api_key=None,
                   temperature=0.1, max_tokens=512, timeout=60, retries=3):
    """调用 VLM 获取页内合并分组，返回 [[1,2,3],[4],...] 或 None。使用结构化输出。"""
    base_url, model_name, api_key = _vlm_config(base_url, model_name, api_key)
    img_b64 = image_to_base64(image)
    prompt = build_intra_prompt(block_infos)
    payload = {
        'model': model_name,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}},
            {'type': 'text', 'text': prompt},
        ]}],
        'temperature': temperature, 'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
        'response_format': _response_format(_intra_json_schema()),
    }
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'}
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(f'{base_url}/chat/completions',
                                 headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            content = resp.json()['choices'][0]['message']['content'].strip()
            logger.info(f'VLM raw response: {content[:200]}')
            result = parse_merge_groups(content)
            if result is not None:
                return result
            logger.warning(f'VLM 返回解析为空 (attempt {attempt}/{retries})')
        except Exception as e:
            logger.error(f'VLM 请求失败 (attempt {attempt}/{retries}): {e}')
        if attempt < retries:
            time.sleep(2)
    return None


# ────────────────────────────────────────────────────────────────
# 跨页合并
# ────────────────────────────────────────────────────────────────

def build_cross_prompt(block_infos_by_page: Dict[int, list], page_sequence: List[int]) -> str:
    """构建跨页合并 prompt。block_infos_by_page: {page_idx: [{index, type, text, is_merged}]}。"""
    page_desc_lines = []
    for page_idx in page_sequence:
        infos = block_infos_by_page.get(page_idx, [])
        lines = [f"第{page_idx}页 (图底部红色页码为页号):"]
        for info in infos:
            desc = f"  index={info['index']}, type={info['type']}"
            if info.get('text'):
                desc += f', text="{info["text"][:80].replace(chr(10), " ")}"'
            if info.get('is_merged'):
                desc += ' (已页内合并)'
            lines.append(desc)
        page_desc_lines.append('\n'.join(lines))
    all_desc = '\n'.join(page_desc_lines)

    return f"""你是一名文档布局分析专家。以下多张图片是同一篇文档的连续页面，每页底部有红色页码。
每页中的区块已用检测框标注编号（index），区块列表如下：

{all_desc}

任务要求：
1. 判断是否存在**跨页分割的同一张图表/表格**（例如一张表格在页A底部开始、在页B顶部延续；或一张图被拆到两页）。
2. 仅合并跨页分割且属于同一视觉元素的区块；**不要**合并属于不同元素、只是位置相邻的区块。
3. 最终仅输出一个 JSON 对象：
{{
  "has_cross_page_merge": true,
  "merge_groups": [
    {{"blocks": [{{"page": 0, "index": 3}}, {{"page": 1, "index": 0}}]}}
  ]
}}
4. 若无跨页合并，输出 {{"has_cross_page_merge": false, "merge_groups": []}}
5. 禁止添加任何解释文字，只返回JSON结果。
"""


def call_vlm_cross(images, block_infos_by_page, page_sequence,
                   base_url=None, model_name=None, api_key=None,
                   temperature=0.1, max_tokens=2048, timeout=120, retries=2):
    """调用 VLM 检测跨页合并，返回 dict 或 None。使用结构化输出（page/index 为 int）。"""
    import json as _json

    base_url, model_name, api_key = _vlm_config(base_url, model_name, api_key)
    prompt = build_cross_prompt(block_infos_by_page, page_sequence)

    content = []
    for img in images:
        img_b64 = image_to_base64(img)
        content.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}})
    content.append({'type': 'text', 'text': prompt})

    payload = {
        'model': model_name,
        'messages': [{'role': 'user', 'content': content}],
        'temperature': temperature, 'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
        'response_format': _response_format(_cross_json_schema()),
    }
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'}

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(f'{base_url}/chat/completions',
                                 headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            content_text = resp.json()['choices'][0]['message']['content']
            logger.info(f'跨页 VLM raw response: {content_text[:200]}')
            return _json.loads(content_text)  # 结构化输出 → 直接解析
        except Exception as e:
            logger.error(f'跨页 VLM 请求失败 (attempt {attempt}/{retries}): {e}')
            # 若结构化输出不被支持（如 400），降级为不带 response_format 重试
            if attempt == 1:
                fallback = dict(payload)
                fallback.pop('response_format', None)
                try:
                    resp2 = requests.post(f'{base_url}/chat/completions',
                                          headers=headers, json=fallback, timeout=timeout)
                    resp2.raise_for_status()
                    import re
                    ct = resp2.json()['choices'][0]['message']['content']
                    match = re.search(r'\{[\s\S]*\}', ct)
                    if match:
                        return _json.loads(match.group())
                except Exception:
                    pass
        if attempt < retries:
            time.sleep(2)
    return None
