from langchain_core.messages import AIMessage
from langchain_ollama import OllamaLLM
from ultralytics import YOLOWorld, YOLO
from ultralytics.models import YOLOE

from YOLOSAM import YoloSAM, Yolo_World_SAM
from changedetection import change_detection
from config import *
from llava import describe_image
from seg import sam_inference, process_video_with_segmentation
from track import process_video_with_tracking
from util import save_result_image

import re


# LLaVA 任务节点
def llava_task(state):
    image_path = state.get("image_path")
    user_message = state["user_input"]

    if not image_path or not os.path.exists(image_path):
        return {"messages": ["未找到图片，请上传图片后再试。"]}

    # 调用 describe_image() 获取描述
    description = describe_image(image_path, user_message)

    return {"messages": [description]}


# 语言模型回答用户问题
def chat_with_llm(state):
    """
    使用 DeepSeek 语言模型进行对话，并流式打印输出。

    :param state: dict, 其中包含 "user_input"
    :return: dict, 返回 AI 生成的消息
    """
    # 加载 DeepSeek 语言模型
    llm = OllamaLLM(model=CHAT_MODEL_NAME)

    user_message = state["user_input"]  # 获取用户输入
    print("AI 回复：", end="", flush=True)  # 提示信息

    response_text = ""  # 用于存储完整回复
    for chunk in llm.stream(user_message):  # 使用流式 API
        print(chunk, end="", flush=True)  # 实时打印流式输出
        response_text += chunk  # 累加完整的回复

    print("\n对话结束！")  # 结束提示
    return {"messages": [AIMessage(content=response_text)]}  # 返回完整的 AI 回复


# 进行目标检测
def detect_objects(state):
    # Load YOLO-WorldX model (replace with your actual weights path)
    # model = YOLOWorld(YOLO_WORLD_MODEL_PATH)
    model = YOLOE(YOLO_E1_MODEL_PATH)  # or select yoloe-11s/m-seg.pt for different sizes
    image_path = state.get("image_path")  # Get the uploaded image path
    user_message = state.get("user_input", "")

    # If the input is not vague, proceed with normal object detection
    candidates = re.split(r'[^a-zA-Z]', user_message)
    # Filter out empty strings
    classes = [word for word in candidates if word]
    if classes:
        model.set_classes(classes)

        results = model.predict(image_path)

        # Ensure 'output.jpg' is in the project root directory
        output_image_path = save_result_image(results, filename="detection_output.jpg")

        return {
            "messages": ["常规图片检测完成! 请检查结果"],
            "image_path": output_image_path  # Return the full path of the output image
        }
    else:
        # Define the system prompt for intent recognition (vague object detection)
        system_prompt = (
            "You are an intent recognition assistant. I will provide a user's question, and your task is to determine if the user has given a vague description. "
            "If the description is vague, extract the relevant objects from the input and return them in the **exact** format: 'object1','object2' description: 'explanation'. "
            "The list of objects should be enclosed in single quotes and separated by commas. The explanation must begin with 'description:' followed by a concise and relevant sentence, also in single quotes. "
            "For example: 'car','bus' description: 'There are five cars in the image'. "
            "If the description is clear and not vague, respond only with 'no'. "
            "Do not include any extra explanation or information—only return the objects and description as specified, or 'no'. "
            "Please answer in English."
        )

        while True:
            # Combine the system prompt with the user message to form the full prompt
            full_prompt = f"{system_prompt}\n\nUser Input: {user_message}\n\nIntent:"

            # Use the describe_image function to analyze the user's intent based on the full prompt
            result = describe_image(image_path, full_prompt).strip().lower()

            # Check if the result contains 'car,bus' and optionally a description
            if result != 'no' and re.match(r'^[a-zA-Z]+(?:\s?[a-zA-Z]+)*(?:,\s?[a-zA-Z]+(?:\s?[a-zA-Z]+)*)*', result):
                # If 'car,bus' or any valid objects like 'car,bus' are found, check if 'description' follows
                if 'description:' in result:
                    description = result.split('description:')[1].strip()  # Extract description part
                    # Proceed with the result and description
                    print(f"Detected objects: {result.split('description:')[0]}")
                    print(f"Description: {description}")
                else:
                    # If no description, just print the detected objects
                    print(f"Detected objects: {result}")
                break  # Exit the loop if a valid answer is found
            else:
                break  # Exit the loop if the result is 'no'

        if result != 'no':
            description = ''
            if 'description:' in result:
                description = result.lower().split('description:')[1].strip()

            vague_object = result.split('description:')[0].strip()

            # 提取被引号包裹的词语
            quoted_words = re.findall(r"'([^']+)'|\"([^\"]+)\"", vague_object)
            quoted_words = [w[0] or w[1] for w in quoted_words]  # 两种引号都可能，取非空的那一个

            # 继续用原来的方式提取其他类名（非字母分隔）
            candidates = re.split(r'[^a-zA-Z]', vague_object)
            other_words = [word for word in candidates if word]

            # 合并去重
            classes = list(set(quoted_words + other_words))

            print("类别:", classes)

            model.set_classes(classes)

            results = model.predict(image_path)

            # Ensure 'output.jpg' is in the project root directory
            output_image_path = save_result_image(results, filename="detection_output.jpg")

            return {
                "messages": ["模糊图片检测完成! 请检查结果"],
                "image_path": output_image_path  # Return the full path of the output image
            }

        else:
            model = YOLOE(YOLO_E2_MODEL_PATH)  # or select yoloe-11s/m-seg.pt for different sizes
            results = model.predict(image_path)

            # Ensure 'output.jpg' is in the project root directory
            output_image_path = save_result_image(results, filename="detection_output.jpg")

            return {
                "messages": ["常规图片检测完成! 请检查结果"],
                "image_path": output_image_path  # Return the full path of the output image
            }


# 光学目标检测任务
def optical_detect_objects(state):
    image_path = state.get("image_path")

    if not os.path.exists(image_path):
        return {"messages": ["未找到图片，请上传图片进行检测。"]}

    # 加载光学目标检测模型
    model = YOLO(YOLO_OPTICAL_MODEL_PATH)  # 替换成你的 OBB 预训练模型

    # 进行 OBB 目标检测
    results = model(image_path)

    # 结果保存路径
    output_image_path = save_result_image(results, filename="optical_output.jpg")

    return {
        "messages": ["光学目标检测完成！请查看检测结果。"],
        "image_path": output_image_path
    }


# SAR 目标检测任务
def SAR_detect_objects(state):
    image_path = state.get("image_path")

    if not os.path.exists(image_path):
        return {"messages": ["未找到图片，请上传图片进行检测。"]}

    # 加载 SAR 目标检测模型
    model = YOLO(YOLO_SAR_MODEL_PATH)  # 替换成你的 SAR 专用模型

    # 执行目标检测
    results = model(image_path)

    # 保存检测结果图像
    output_image_path = save_result_image(results, filename="sar_output.jpg")

    return {
        "messages": ["SAR 目标检测完成！请查看检测结果。"],
        "image_path": output_image_path
    }


# 图像分割任务
def segment_image(state):
    """
    使用 SAM 进行全局分割，并根据用户的模糊输入执行图像分割。

    :param state: dict, 包含图像路径和用户输入的信息
    :return: dict, 包括分割完成的消息和输出图像路径
    """
    image_path = state.get("image_path")
    user_message = state.get("user_input", "")

    # If the input is not vague, proceed with normal object detection
    candidates = re.split(r'[^a-zA-Z]', user_message)
    # Filter out empty strings
    classes = [word for word in candidates if word]
    if classes:
        visualizer = Yolo_World_SAM(
            yolo_model_path=YOLO_WORLD_MODEL_PATH,
            sam_model_path=SAM_MODEL_PATH,
            class_names=classes,
            save_filename=SAM_SAVE_FILENAME  # 最终结果保存路径
        )

        output_image_path = visualizer.process_image(image_path)
        return {
            "messages": [f"分割完成！检测到您描述的对象：{', '.join(classes)}。请查看结果。"],
            "image_path": output_image_path
        }
    else:
        # 定义系统提示，用于判断是否为模糊对象描述
        system_prompt = (
            "You are an intent recognition assistant. I will provide a user's question, and your task is to determine if the user has given a vague description. "
            "If the description is vague, extract the relevant objects from the input and return them in the **exact** format: 'object1','object2' description: 'explanation'. "
            "The list of objects should be enclosed in single quotes and separated by commas. The explanation must begin with 'description:' followed by a concise and relevant sentence, also in single quotes. "
            "For example: 'car','bus' description: 'There are five cars in the image'. "
            "If the description is clear and not vague, respond only with 'no'. "
            "Do not include any extra explanation or information—only return the objects and description as specified, or 'no'. "
            "Please answer in English."
        )

        while True:
            # Combine the system prompt with the user message to form the full prompt
            full_prompt = f"{system_prompt}\n\nUser Input: {user_message}\n\nIntent:"

            # Use the describe_image function to analyze the user's intent based on the full prompt
            result = describe_image(image_path, full_prompt).strip().lower()

            # Check if the result contains 'car,bus' and optionally a description
            if result != 'no' and re.match(r'^[a-zA-Z]+(?:\s?[a-zA-Z]+)*(?:,\s?[a-zA-Z]+(?:\s?[a-zA-Z]+)*)*', result):
                # If 'car,bus' or any valid objects like 'car,bus' are found, check if 'description' follows
                if 'description:' in result:
                    description = result.lower().split('description:')[1].strip()  # Extract description part
                    # Proceed with the result and description
                    print(f"Detected objects: {result.split('description:')[0]}")
                    print(f"Description: {description}")
                else:
                    # If no description, just print the detected objects
                    print(f"Detected objects: {result}")
                break  # Exit the loop if a valid answer is found
            else:
                break  # Exit the loop if the result is 'no'

        if result != 'no':
            description = ''
            if 'description:' in result:
                description = result.lower().split('description:')[1].strip()

            vague_object = result.split('description:')[0].strip()

            # 提取被引号包裹的词语
            quoted_words = re.findall(r"'([^']+)'|\"([^\"]+)\"", vague_object)
            quoted_words = [w[0] or w[1] for w in quoted_words]  # 两种引号都可能，取非空的那一个

            # 继续用原来的方式提取其他类名（非字母分隔）
            candidates = re.split(r'[^a-zA-Z]', vague_object)
            other_words = [word for word in candidates if word]

            # 合并去重
            classes = list(set(quoted_words + other_words))

            print("类别:", classes)

            if classes:
                visualizer = Yolo_World_SAM(
                    yolo_model_path=YOLO_WORLD_MODEL_PATH,
                    sam_model_path=SAM_MODEL_PATH,
                    class_names=classes,
                    save_filename=SAM_SAVE_FILENAME  # 最终结果保存路径
                )

                output_image_path = visualizer.process_image(image_path)
                return {
                    "messages": [
                        f"分割到物体: {', '.join(classes)}。"
                        f"原因: {description if description else '未提供描述'}"
                    ],
                    "image_path": output_image_path  # Return the full path of the output image
                }


# 图像分割任务
def optical_segment_objects(state):
    """
    使用 SAM 进行全局分割，并根据用户的模糊输入执行图像分割。

    :param state: dict, 包含图像路径和用户输入的信息
    :return: dict, 包括分割完成的消息和输出图像路径
    """
    image_path = state.get("image_path")

    visualizer = YoloSAM(
        yolo_model_path=YOLO_OPTICAL_MODEL_PATH,
        sam_model_path=SAM_MODEL_PATH,
        save_filename=OPTICAL_SEGMENT_SAVE_FILENAME  # 最终结果保存路径
    )

    output_image_path = visualizer.process_image(image_path)
    return {
        "messages": [f"可见光图像分割完成！请查看结果。"],
        "image_path": output_image_path
    }


# 图像分割任务
def SAR_segment_objects(state):
    """
    使用 SAM 进行全局分割，并根据用户的模糊输入执行图像分割。

    :param state: dict, 包含图像路径和用户输入的信息
    :return: dict, 包括分割完成的消息和输出图像路径
    """
    image_path = state.get("image_path")
    #
    # output_image_path = sam_inference("models/sam2.1_l.pt", image_path, "result/sar_segment_output.jpg")
    #
    # return {
    #     "messages": [f"SAR图像分割完成！请查看结果。"],
    #     "image_path": output_image_path
    # }

    visualizer = YoloSAM(
        yolo_model_path=YOLO_SAR_MODEL_PATH,
        sam_model_path=SAM_MODEL_PATH,
        save_filename=SAR_SEGMENT_SAVE_FILENAME  # 最终结果保存路径
    )

    output_image_path = visualizer.process_image(image_path)
    return {
        "messages": [f"SAR图像分割完成！请查看结果。"],
        "image_path": output_image_path
    }


# 全景分割任务
def panorama_segment(state):
    image_path = state.get("image_path")

    output_image_path = sam_inference(SAM_MODEL_PATH, image_path, "result/panorama_segment_output.jpg")

    return {
        "messages": [f"全景分割完成！请查看结果。"],
        "image_path": output_image_path
    }


# 视频分割任务
def segment_video(state):
    """
    使用 yolov11 进行全局分割，并返回结果。

    :param state: dict, 包含图像路径的信息
    :return: dict, 包括分割完成的消息和输出图像路径
    """
    video_path = state["video_path"]
    output_video_path = SEGMENT_VIDEO_PATH
    model_path = YOLO_SEG_MODEL_PATH

    # 运行 SAM 进行全局分割
    process_video_with_segmentation(video_path, output_video_path, model_path)

    return {
        "messages": ["视频分割完成！请查看结果。"],
        "image_path": output_video_path
    }


# ✅ task_interface.py 或当前文件中新增
def track_video(state):
    video_path = state["video_path"]
    output_video_path = TRACKING_VIDEO_PATH

    process_video_with_tracking(video_path=video_path, output_path=output_video_path)

    return {
        "messages": ["目标跟踪完成！请查看跟踪结果。"],
        "image_path": output_video_path
    }


def change_detect_task(state):
    image1_path = state["image_path_1"]
    image2_path = state["image_path_2"]
    output_path = CHANGE_DETECTION_RESULT_PATH

    os.makedirs(os.path.dirname(output_path), exist_ok=True)  # 确保目录存在

    # 调用你的灰度差分检测函数
    change_detection(image_path1=image1_path, image_path2=image2_path, output_path=output_path, thresh=80)

    return {
        "messages": ["变化检测完成！请查看变化区域。"],
        "image_path": output_path
    }