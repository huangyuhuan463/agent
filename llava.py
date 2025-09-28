import base64
import io
import json
import time

import requests
from PIL import Image

from config import VLM_MODEL_NAME


# 读取图片并转换为 Base64
def image_to_base64(image_path):
    with Image.open(image_path) as img:
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")  # ✅ 确保格式一致
        img_bytes = buffer.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode("utf-8")
        return img_base64


def describe_image(image_path, prompt="请描述该图片,中文回答"):
    """
    发送请求到 Ollama LLaVA 进行图像描述，并在 `print` 时流式输出，同时记录耗时。
    """
    # 读取图片并转换为 Base64
    image_base64 = image_to_base64(image_path)

    # === 计时开始 ===
    t0 = time.perf_counter()

    # 发送请求到 Ollama LLaVA，开启流式传输
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": VLM_MODEL_NAME,
            "prompt": prompt,
            "images": [image_base64],
            "stream": True
        },
        stream=True  # ✅ 开启流式模式
    )

    print("生成描述中...")  # 任务开始提示

    response_text = ""  # 存储完整的描述

    # 逐行读取数据流
    for line in response.iter_lines():
        if line:
            try:
                data = json.loads(line.decode("utf-8").strip())  # 解析 JSON
                chunk = data.get("response", "")  # 获取生成的文本
                print(chunk, end="", flush=True)  # ✅ 实时打印
                response_text += chunk  # ✅ 累加完整文本
            except json.JSONDecodeError:
                print("【流数据解析失败】", line.decode("utf-8"))

    print("\n描述完成！")  # 任务完成提示

    # === 计时结束 ===
    t1 = time.perf_counter()
    elapsed_ms = int((t1 - t0) * 1000)
    print(f"[describe_image] 执行耗时: {elapsed_ms} ms")

    return response_text  # ✅ 返回完整描述

# # 调用函数
# description = describe_image("uploads/user_image.png")
# print("LLaVA 解析的图片描述：", description)
