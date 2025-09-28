import os
import shutil
import tempfile

import gradio as gr
from PIL import Image
from langchain_core.messages import HumanMessage

from langgraph_workflow import app
from perf_monitor import get_vram_stats_before, timeit_ms, get_vram_stats_after, format_stats_md
from util import format_ai_response


# ✅ 安全复制到 Gradio 临时目录
def make_gradio_file_safe(path):
    temp_path = os.path.join(tempfile.gettempdir(), os.path.basename(path))
    shutil.copy(path, temp_path)
    return temp_path


# ✅ 主处理逻辑
# ✅ 主处理逻辑（只调用一次 app.invoke，并统计时延/显存）
def chat_interface(text, file, image1, image2):
    state = {
        "user_input": text,
        "messages": [HumanMessage(content=text)],
        "image_path": None,
        "video_path": None,
        "image_path_1": None,
        "image_path_2": None,
    }

    # 处理双图输入
    if image1 and image2:
        os.makedirs("uploads", exist_ok=True)
        path1 = "uploads/change1.jpg"
        path2 = "uploads/change2.jpg"
        Image.open(image1).convert("RGB").save(path1)
        Image.open(image2).convert("RGB").save(path2)
        state["image_path_1"] = os.path.abspath(path1)
        state["image_path_2"] = os.path.abspath(path2)

    # 处理单个图片或视频
    elif file:
        file_path = file.name
        ext = os.path.splitext(file_path)[-1].lower()

        # ✅ 补上 .tif
        if ext in [".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"]:
            image = Image.open(file_path).convert("RGB")
            image_path = "uploads/user_image.jpg"
            os.makedirs("uploads", exist_ok=True)
            image.save(image_path)
            state["image_path"] = os.path.abspath(image_path)

        elif ext in [".mp4", ".mov", ".avi"]:
            video_path = "uploads/user_video" + ext
            os.makedirs("uploads", exist_ok=True)
            shutil.copyfile(file_path, video_path)
            state["video_path"] = os.path.abspath(video_path)

        else:
            return "不支持的文件格式", None, None, None

    elif not text.strip():
        return "请上传一张图片、视频，或进行变化检测时上传两张图像，或至少输入文字内容", None, None, None

    # === 计时 & 显存统计：开始（只调用一次） ===
    vram_snapshot = get_vram_stats_before()
    result, latency_ms = timeit_ms(app.invoke, state)
    vram_stats = get_vram_stats_after(vram_snapshot)
    # === 计时 & 显存统计：结束 ===

    # 基于这一次的 result 取输出
    output_text = result.get("messages", ["\u65e0\u8f93\u51fa"])[-1]
    formatted_response = format_ai_response(output_text)
    formatted_response += format_stats_md(latency_ms, vram_stats)

    # 如果你的 workflow 在 result 里返回了生成文件路径，优先取这一次
    output_path = result.get("image_path") or result.get("video_path")

    if output_path:
        safe_path = make_gradio_file_safe(output_path)
        ext = os.path.splitext(safe_path)[-1].lower()
        if ext in [".mp4", ".mov", ".avi"]:
            return formatted_response, None, safe_path, safe_path
        else:
            return formatted_response, safe_path, None, None

    return formatted_response, None, None, None


# ✅ 预览上传图像或视频
def preview_upload(file):
    if file is None:
        return gr.update(visible=False), gr.update(visible=False)
    ext = os.path.splitext(file.name)[-1].lower()
    if ext in [".tif", ".jpg", ".jpeg", ".png", ".bmp"]:
        return gr.update(value=file.name, visible=True), gr.update(visible=False)
    elif ext in [".mp4", ".mov", ".avi"]:
        return gr.update(visible=False), gr.update(value=file.name, visible=True)
    return gr.update(visible=False), gr.update(visible=False)


# ✅ 提示词列表
preset_prompts = [
    # 通用图像任务（general） - 支持开放词汇
    "请检测这张图片中的所有物体，并返回检测结果",  # 自由物体检测
    "请描述这张图片的内容，并提供详细信息，中文回答",  # 图像理解（适合通用图像）
    "请分析这张图片，其中是否存在异常情况，中文回答",  # 通用图像异常检测
    "请对car和bus进行分割，并输出结果",
    "请对视频中的目标进行跟踪，并输出视频结果",  # 视频目标跟踪（适合通用视频）
    "请对视频中的目标进行分割，并输出视频结果",  # 视频目标跟踪（适合通用视频）

    # 光学遥感图像任务（optical） - 只支持有限类检测
    "请对这张遥感图像进行船的目标检测",  # 限定类目标
    "请对这张遥感图像进行语义分割",  # 语义分割任务
    "请检测并标注这张遥感图像中的飞机",  # 光学遥感中的飞机检测

    # SAR遥感图像任务（sar） - 通常仅支持特定类
    "请对这张SAR图像进行目标检测",  # SAR图像中的常见可识别目标
    "请检测这张SAR图像中的旋转目标，并绘制定向框",  # SAR中的定向目标检测
    "请对两张SAR图像进行变化检测，并标注出变化区域"  # SAR常见任务：变化检测
]


def update_textbox_and_inputs(prompt):
    show_change = "变化检测" in prompt
    return (
        prompt,
        gr.update(visible=not show_change),
        gr.update(visible=show_change),
        gr.update(visible=show_change),
    )


def update_ui(text, img_path, video_path, video_file):
    return (
        text,
        gr.update(value=img_path, visible=img_path is not None),
        gr.update(value=video_path, visible=video_path is not None),
        gr.update(value=video_file, visible=video_file is not None),
    )


with gr.Blocks() as demo:
    gr.Markdown("## 🌟低空智能体对话Demo")

    with gr.Row():
        dropdown = gr.Dropdown(choices=preset_prompts, label="选择提示词", interactive=True)
        text_input = gr.Textbox(label="请输入问题或检测指令", placeholder="例如：请对视频中的目标进行跟踪")

    file_input = gr.File(label="上传图片或视频 (optional)",
                         file_types=[".jpg", ".tif", ".jpeg", ".png", ".bmp", ".mp4", ".mov", ".avi"], visible=True)

    with gr.Row():
        preview_image = gr.Image(label="上传图片预览", visible=False)
        preview_video = gr.Video(label="上传视频预览", visible=False)

    with gr.Row():
        image_input_1 = gr.Image(label="变化检测图像 1", type="filepath", visible=False)
        image_input_2 = gr.Image(label="变化检测图像 2", type="filepath", visible=False)

    with gr.Row():
        submit_button = gr.Button("开始处理")

    processing_info = gr.Markdown("🚀 正在处理请稍候...", visible=False)

    text_output = gr.Markdown(label="AI 回复")
    image_output = gr.Image(label="处理结果（图片）", type="filepath", visible=False)
    video_output = gr.Video(label="处理结果（播放）", visible=False)
    video_download = gr.File(label="处理结果视频（下载）", visible=False)

    dropdown.change(
        fn=update_textbox_and_inputs,
        inputs=[dropdown],
        outputs=[text_input, file_input, image_input_1, image_input_2]
    )

    file_input.change(
        fn=preview_upload,
        inputs=[file_input],
        outputs=[preview_image, preview_video]
    )

    submit_button.click(
        fn=lambda: gr.update(visible=True),
        outputs=[processing_info]
    ).then(
        fn=chat_interface,
        inputs=[text_input, file_input, image_input_1, image_input_2],
        outputs=[text_output, image_output, video_output, video_download]
    ).then(
        fn=update_ui,
        inputs=[text_output, image_output, video_output, video_download],
        outputs=[text_output, image_output, video_output, video_download]
    ).then(
        fn=lambda: gr.update(visible=False),
        outputs=[processing_info]
    )

if __name__ == "__main__":
    demo.launch()
