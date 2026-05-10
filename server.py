#!/usr/bin/env python3
"""
魔搭社区 Qwen-Image 图像生成 MCP Server
每天2000次免费调用，中文文本渲染能力最强
"""

import asyncio
import base64
import os
import sys
from typing import Any

import aiohttp
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent


API_BASE = "https://api-inference.modelscope.cn/v1"
API_KEY = os.getenv("MODELSCOPE_ACCESS_TOKEN", "")
MODEL = "Qwen/Qwen-Image"

# 支持的分辨率列表
SUPPORTED_SIZES = [
    "1024x1024",  # 1:1
    "1024x768",   # 4:3
    "768x1024",   # 3:4
    "1280x720",   # 16:9
    "720x1280",   # 9:16
    "1440x720",   # 2:1 横屏壁纸
]

# 创建 MCP Server 实例
server = Server("qwen-image-modelscope", "1.0.0")


async def generate_image(
    prompt: str,
    size: str = "1024x1024",
    negative_prompt: str = "",
    seed: int = -1,
    steps: int = 50
) -> dict[str, Any]:
    """调用魔搭 Qwen-Image 生成图像（异步模式）"""
    if not API_KEY:
        return {
            "success": False,
            "error": "MODELSCOPE_ACCESS_TOKEN 环境变量未设置"
        }

    # 验证分辨率
    if size not in SUPPORTED_SIZES:
        return {
            "success": False,
            "error": f"不支持的分辨率: {size}。支持: {', '.join(SUPPORTED_SIZES)}"
        }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "X-ModelScope-Async-Mode": "true"  # 启用异步模式
    }

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "size": size,
    }

    # 可选参数
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    if seed != -1:
        payload["seed"] = seed
    if steps != 50:
        payload["steps"] = steps

    async with aiohttp.ClientSession() as session:
        try:
            # 第一步：提交任务
            async with session.post(
                f"{API_BASE}/images/generations",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    return {
                        "success": False,
                        "error": f"API 调用失败: {response.status} - {error_text[:200]}"
                    }

                result = await response.json()

                # 检查错误
                if "error" in result:
                    return {
                        "success": False,
                        "error": result.get("error", {}).get("message", "未知错误")
                    }

                # 获取 task_id
                task_id = result.get("id") or result.get("task_id")
                if not task_id:
                    return {
                        "success": False,
                        "error": f"API 返回缺少 task_id: {result}"
                    }

            # 第二步：轮询获取结果
            max_attempts = 60  # 最多轮询 60 次（约 2 分钟）
            poll_interval = 2  # 每次间隔 2 秒

            for attempt in range(max_attempts):
                await asyncio.sleep(poll_interval)

                async with session.get(
                    f"{API_BASE}/tasks/{task_id}",
                    headers={"Authorization": f"Bearer {API_KEY}"},
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as poll_response:
                    if poll_response.status != 200:
                        continue

                    poll_result = await poll_response.json()

                    # 检查任务状态
                    status = poll_result.get("status", "").lower()
                    if status == "succeeded" or status == "completed":
                        # 任务完成，获取图像数据
                        image_data = poll_result.get("output", {}).get("images", [])[0] if poll_result.get("output", {}).get("images") else None

                        if not image_data:
                            return {
                                "success": False,
                                "error": "任务完成但返回数据格式异常"
                            }

                        # 获取 base64 数据
                        image_base64 = image_data.get("b64_json")
                        if not image_base64:
                            image_url = image_data.get("url")
                            if image_url:
                                try:
                                    async with session.get(image_url, timeout=aiohttp.ClientTimeout(total=30)) as img_resp:
                                        if img_resp.status == 200:
                                            image_bytes = await img_resp.read()
                                            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                                        else:
                                            return {
                                                "success": False,
                                                "error": f"图片下载失败: {img_resp.status}"
                                            }
                                except asyncio.TimeoutError:
                                    return {
                                        "success": False,
                                        "error": "图片下载超时"
                                    }

                        if not image_base64:
                            return {
                                "success": False,
                                "error": "任务完成但缺少图像数据"
                            }

                        return {
                            "success": True,
                            "image_base64": image_base64,
                            "width": int(size.split("x")[0]),
                            "height": int(size.split("x")[1]),
                            "model": MODEL,
                            "seed": seed,
                            "task_id": task_id
                        }

                    elif status == "failed":
                        return {
                            "success": False,
                            "error": f"任务失败: {poll_result.get('error', {}).get('message', '未知错误')}"
                        }

                    elif status in ["pending", "processing", "running"]:
                        # 任务仍在进行中，继续轮询
                        continue

            # 轮询超时
            return {
                "success": False,
                "error": f"任务轮询超时（已等待 {max_attempts * poll_interval} 秒），请稍后查看任务状态"
            }

        except asyncio.TimeoutError:
            return {
                "success": False,
                "error": "API 请求超时"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"发生未知错误: {str(e)}"
            }


@server.list_tools()
async def handle_list_tools() -> list[Tool]:
    """列出可用的 MCP 工具"""
    return [
        Tool(
            name="generate_qwen_image",
            description=f"""使用魔搭社区的 Qwen-Image 模型生成图像。

**特点：**
- 中文文本渲染能力最强，适合生成海报、PPT、含文字的图片
- 每天免费 2000 次调用
- 支持多种分辨率

**支持分辨率：**
{', '.join(SUPPORTED_SIZES)}

**使用场景：**
- 中文海报设计（对联、牌匾、标题）
- 电商产品图（含中文文字）
- PPT 插图、图表
- 中国风、书法作品
""",
            inputSchema={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "图像描述提示词，支持中文。如：'一张端午节海报，中央写着\"端午安康\"，红色背景，粽子图案'"
                    },
                    "size": {
                        "type": "string",
                        "description": f"图像尺寸。默认 '1024x1024'。支持: {', '.join(SUPPORTED_SIZES)}",
                        "default": "1024x1024"
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "负向提示词，描述不希望出现的内容。如：'模糊，低质量，变形'",
                        "default": ""
                    },
                    "seed": {
                        "type": "integer",
                        "description": "随机种子，-1 表示随机。固定种子可复现相同结果",
                        "default": -1
                    },
                    "steps": {
                        "type": "integer",
                        "description": "采样步数，范围 1-100。步数越高质量越好但速度越慢",
                        "default": 50
                    }
                },
                "required": ["prompt"]
            }
        )
    ]


@server.call_tool()
async def handle_call_tool(name: str, arguments: Any) -> list[TextContent]:
    """调用工具"""
    if name == "generate_qwen_image":
        prompt = arguments.get("prompt", "")
        size = arguments.get("size", "1024x1024")
        negative_prompt = arguments.get("negative_prompt", "")
        seed = arguments.get("seed", -1)
        steps = arguments.get("steps", 50)

        if not prompt:
            return [TextContent(
                type="text",
                text="错误: 缺少必需参数 'prompt'"
            )]

        result = await generate_image(prompt, size, negative_prompt, seed, steps)

        if result["success"]:
            return [TextContent(
                type="text",
                text=f"""✅ Qwen-Image 图像生成成功！

**配置信息：**
- 尺寸: {result['width']}x{result['height']}
- 模型: {result['model']}
- 随机种子: {result['seed']}

**Base64 数据（前100字符）：**
{result['image_base64'][:100]}...

**完整 Base64 数据：**
{result['image_base64']}
"""
            )]
        else:
            return [TextContent(
                type="text",
                text=f"❌ 图像生成失败: {result['error']}"
            )]

    return [TextContent(
        type="text",
        text=f"未知工具: {name}"
    )]


async def main():
    """启动 MCP Server"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
