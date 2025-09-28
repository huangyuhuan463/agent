import os
import re
from langchain_core.messages import AIMessage
from PIL import Image, ImageStat


def format_ai_response(content):
    """解析 AI 输出，提取 <think> 内外内容，并格式化"""

    # **确保 content 是字符串**
    if isinstance(content, AIMessage):
        content = content.content  # **提取字符串**
    elif not isinstance(content, str):
        content = str(content)

    # **提取 `<think>...</think>` 内的内容**
    think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
    think_text = think_match.group(1).strip() if think_match else ""

    # **获取 `<think>` 之后的正式回答**
    answer = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    # **格式化：让 `<think>` 变成淡灰色**
    formatted_think = f'<span style="color:gray; font-size:0.9em;">{think_text}</span>'

    return f"{formatted_think}\n\n{answer}"  # ✅ 返回 Markdown 解析的 HTML


def extract_intent_from_llm_response(llm_response):
    """
    从 LLM 返回的 AIMessage 中提取最终意图类别。

    :param llm_response: dict，包含 messages 列表
    :return: str，提取的意图类别，例如 "目标检测"、"图像描述"
    """
    content = llm_response["messages"][0].content.strip()

    # 从结尾提取最后一行（去掉 <think> 块）
    if "</think>" in content:
        intent_line = content.split("</think>")[-1].strip()
    else:
        intent_line = content.strip()

    # 只取最后一行文本（防止多余空行）
    intent = intent_line.splitlines()[-1].strip()

    return intent


def save_result_image(results, filename="output.jpg", save_dir="result"):
    """
    保存图像结果到指定目录。

    :param results: ultralytics生成的图像列表
    :param filename: 保存的文件名，默认为 "output.jpg"。
    :param save_dir: 保存目录，默认为 "result"。
    """
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)

    # 生成完整的保存路径
    output_image_path = os.path.join(save_dir, filename)

    results[0].save(output_image_path)
    print(f"Image saved at: {output_image_path}")

    return output_image_path


def match_keywords(text, regex_list):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in regex_list)


def analyze_image_properties(image_path):
    with Image.open(image_path) as img:
        img = img.convert('RGB')
        # 判断是否为灰度图：所有像素点R=G=B（允许少量误差）
        is_grayscale = all(abs(r - g) < 5 and abs(r - b) < 5 for r, g, b in img.getdata())

    return {
        "is_grayscale": is_grayscale
    }
