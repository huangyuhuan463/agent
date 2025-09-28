import os
from collections import defaultdict
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def process_video_with_tracking(
        video_path: str,
        model_path: str,
        output_path: str,
        save_output: bool = True
):

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if save_output:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    track_history = defaultdict(lambda: [])

    with tqdm(total=total_frames, desc=f"Processing {video_path}") as pbar:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            results = model.track(frame, persist=True)

            # 安全地处理目标框与ID
            if results and hasattr(results[0], "boxes"):
                boxes = results[0].boxes.xywh.cpu()
                track_ids = results[0].boxes.id
                if track_ids is not None:
                    track_ids = track_ids.int().cpu().tolist()
                else:
                    track_ids = []
            else:
                boxes = []
                track_ids = []

            annotated_frame = results[0].plot() if results else frame

            # 绘制轨迹
            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                track = track_history[track_id]
                track.append((float(x), float(y)))
                if len(track) > 30:
                    track.pop(0)
                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated_frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

            if save_output:
                out.write(annotated_frame)

            pbar.update(1)

    cap.release()
    if save_output:
        out.release()

    print(f"✅ 处理完成，结果已保存至：{output_path}")

