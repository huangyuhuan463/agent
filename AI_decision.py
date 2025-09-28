import os
import time

from langchain_core.messages import AIMessage
from langchain_ollama import OllamaLLM

from config import CHAT_MODEL_NAME
from llava import describe_image
from util import extract_intent_from_llm_response, analyze_image_properties


# 设置入口点：根据上传内容判断 input_type
def input_type_decision(state):
    video_path = state.get("video_path", "")
    image_path1 = state.get("image_path_1", "")
    image_path2 = state.get("image_path_2", "")
    image_path = state.get("image_path", "")

    # 如果上传了视频文件，优先判断为视频任务
    if video_path:
        return {"next": "video"}

    # 如果上传了两张图像，认为是变化检测
    if image_path1 and image_path2:
        return {"next": "images"}

    # 如果只上传了一张图像，进入图像任务分支
    if image_path:
        return {"next": "image"}

    # 否则默认当作文本任务（例如仅 user_input 存在）
    return {"next": "text"}


# ========== 视频任务二级决策 ==========
def video_decision(state):
    user_input = state.get("user_input", "").lower()

    # 关键词列表（可扩展）
    tracking_keywords = ["track", "tracking", "目标跟踪", "跟踪", "追踪", "视频跟踪"]
    segmentation_keywords = ["segment", "segmentation", "视频分割", "分割", "区域分割", "掩码", "mask"]

    # 优先判断“目标跟踪”关键词
    if any(kw in user_input for kw in tracking_keywords):
        return {"next": "track"}

    # 然后判断“视频分割”关键词
    if any(kw in user_input for kw in segmentation_keywords):
        return {"next": "video_segment"}

    # 未命中关键词时的兜底策略：
    # 可以根据已有视频任务类型预设默认行为
    # 也可以加入“追问用户”的逻辑（扩展功能）
    return {"next": "track"}  # 默认走视频分割


def process_user_input(state):
    custom_prompt = (
        "你是一个意图识别助手，我将提供一个用户的问题，请你判断它属于以下哪一种类型：\n\n"
        "- 目标检测（例如，识别图像中的人、车辆、物体等，并用矩形框标出）\n"
        "- 图像分割（例如，将图像中不同区域或物体用掩码区分出来，如语义分割或实例分割）\n"
        "- 图像描述（例如，用一句话描述图像中的主要内容或场景）\n\n"
        "请**直接返回上面类型中的一个完整名称**（如“图像分割”），**不要返回编号或其他解释**。"
    )

    # === 计时开始 ===
    t0 = time.perf_counter()

    user_input = state["user_input"].lower()

    if any(kw in user_input for kw in ["目标检测", "detect", "识别", "检测"]):
        result = {"next": "detect"}
    elif any(kw in user_input for kw in ["图像分割", "segment", "分割", "mask"]):
        result = {"next": "segment"}
    else:
        llm_response = detect_intent_with_llm(state, custom_prompt)
        llm_text = extract_intent_from_llm_response(llm_response).lower().replace(" ", "")

        if "目标检测" in llm_text:
            result = {"next": "detect"}
        elif "图像分割" in llm_text:
            result = {"next": "segment"}
        elif "图像描述" in llm_text:
            result = {"next": "llava"}
        else:
            # 默认认为是图像描述 / 视觉问答
            result = {"next": "llava"}

    # === 计时结束 ===
    t1 = time.perf_counter()
    elapsed_ms = int((t1 - t0) * 1000)
    print(f"Deepseek意图识别执行耗时: {elapsed_ms} ms")

    return result


def detect_intent_with_llm(state, system_prompt: str):
    """
    使用 deepseek-r1:8b 模型判断用户输入意图，返回类型分类。

    :param state: dict，包含 "user_input"
    :param system_prompt: str，自定义提示词内容（需包含分类标准）
    :return: dict，包含意图类型字符串
    """
    user_input = state["user_input"]
    llm = OllamaLLM(model=CHAT_MODEL_NAME)

    # 构造完整提示
    full_prompt = f"{system_prompt}\n\n用户输入：{user_input}\n\n意图是："

    print("AI 判断意图：", end="", flush=True)
    response_text = ""
    for chunk in llm.stream(full_prompt):
        print(chunk, end="", flush=True)
        response_text += chunk
    print("\n判断结束！")

    return {"messages": [AIMessage(content=response_text)]}


def classify_image_type(state):
    image_path = state.get("image_path", "")

    if not image_path or not os.path.exists(image_path):
        return {"messages": ["图片路径无效"]}

    # 步骤一：先分析图像属性
    analysis = analyze_image_properties(image_path)

    if analysis["is_grayscale"]:
        print("[DEBUG] 图像为灰度图，判定为 SAR 图像")
        return {"image_type": "sar"}

    user_input = state["user_input"].lower()

    # 2. 优先通过关键词判断意图
    if any(kw in user_input for kw in ["遥感", "可见光"]):
        return {"image_type": "visible"}

    # 步骤三：非灰度图，进一步判断是否是遥感图像
    prompt = (
        "Please determine whether this image is a high-altitude remote sensing image taken from a satellite or a high-flying drone, "
        "with an aerial top-down view of a large area (such as buildings, roads, farmland, or terrain). "
        "If it is a high-altitude remote sensing image, answer 'yes'; otherwise, answer 'no'."
        "Answer strictly 'yes' or 'no' with no additional text."
    )
    result = describe_image(image_path, prompt).strip().lower()

    if "yes" in result:
        return {"image_type": "visible"}
    else:
        return {"image_type": "world"}


def classify_for_detect(state):
    return classify_image_type(state)


def classify_for_segment(state):
    # 1. 调用图像类型分类工具
    image_type_dict = classify_image_type(state)
    image_type = image_type_dict.get("image_type", "unknown")

    user_input = state["user_input"].lower()

    # 2. 优先通过关键词判断意图
    if any(kw in user_input for kw in ["全景", "panorama"]):
        intent = "panorama"
    elif any(kw in user_input for kw in ["目标", "语义", "object"]):
        intent = "object"
    else:
        # 3. 如果关键词未命中，则调用LLM识别意图
        custom_prompt = (
            "你是一个用户任务意图识别助手，我将提供一个用户的输入，请你判断它属于以下哪一种分割类型：\n\n"
            "- 全景分割（例如，对整张图像进行区域划分，将图像中的所有区域都进行分类和分割，包括背景、道路、天空、建筑、树木等）\n"
            "- 目标分割（例如，仅对用户关心的特定目标进行分割，如分割出图像中的某个车辆、人或飞机等，而不关心图像中的其他区域）\n\n"
            "请直接返回上面类型中的一个完整名称（如“全景分割”或“目标分割”），不要返回编号或其他解释。"
        )
        llm_response = detect_intent_with_llm(state, custom_prompt)
        llm_text = extract_intent_from_llm_response(llm_response).lower().replace(" ", "")
        intent = "panorama" if "全景" in llm_text else "object"

    # 4. 更新 state 并返回
    state["image_type"] = image_type
    state["next"] = intent
    return state

