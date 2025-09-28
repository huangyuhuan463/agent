# 模型名称统一配置
# 获取项目根目录（config.py 所在目录）
import os

project_root = os.path.abspath(os.path.dirname(__file__))

# 模型路径
CHAT_MODEL_NAME = "deepseek-r1:8b"  # ✅ 已更新为 8b 版本
VLM_MODEL_NAME = "llava:13b"
YOLO_WORLD_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yolov8x-worldv2.pt"))
YOLO_E1_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yoloe-11l-seg.pt"))
YOLO_E2_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yoloe-11l-seg-pf.pt"))
YOLO_OPTICAL_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yolo11x-obb.pt"))
YOLO_SAR_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yolo11l-sar.pt"))
YOLO_SEG_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "yolo11x-seg.pt"))
SAM_MODEL_PATH = os.path.abspath(os.path.join(project_root, "models", "sam2.1_l.pt"))

# 结果保存路径
SAVE_DIR = os.path.abspath(os.path.join(project_root, "result"))
SAM_SAVE_FILENAME = os.path.join(SAVE_DIR, "sam_output.jpg")
OPTICAL_SEGMENT_SAVE_FILENAME = os.path.join(SAVE_DIR, "optical_segment_output.jpg")
SAR_SEGMENT_SAVE_FILENAME = os.path.join(SAVE_DIR, "sar_segment_output.jpg")
SEGMENT_VIDEO_PATH = os.path.join(SAVE_DIR, "segment_result.mp4")
TRACKING_VIDEO_PATH = os.path.join(SAVE_DIR, "tracking_result.mp4")
CHANGE_DETECTION_RESULT_PATH = os.path.join(SAVE_DIR, "change_detection_result.jpg")  # ✅ 新增变化检测结果路径


