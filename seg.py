import os

import cv2
from ultralytics import SAM
from ultralytics import solutions

from util import save_result_image


def sam_inference(model_path, image_path, output_path="output.jpg"):
    """
    运行 FastSAM 进行全局分割，并保存结果。

    :param model_path: str, SAM 模型路径
    :param image_path: str, 输入图像路径
    :param output_path: str, 结果保存路径（默认 "output.jpg"）
    :return: None
    """
    # 加载 FastSAM 模型
    model = SAM(model_path)

    # 进行全局分割
    results = model(image_path, device="0", retina_masks=True, imgsz=512, conf=0.5, iou=0.9)

    # 确保 `output_path` 目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 保存结果
    output_image_path = save_result_image(results, filename="sam_output.jpg")

    return output_image_path


def process_video_with_segmentation(input_video_path: str, output_video_path: str, model_path: str):
    """
    Processes a video, applies instance segmentation on each frame, and saves the result to an output video file.

    :param input_video_path: Path to the input video file.
    :param output_video_path: Path to save the output segmented video.
    :param model_path: Path to the pre-trained model.
    """
    cap = cv2.VideoCapture(input_video_path)
    assert cap.isOpened(), "Error reading video file"

    # Get video properties
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

    # Initialize video writer (MP4 format)
    video_writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Initialize instance segmentation object
    isegment = solutions.InstanceSegmentation(
        show=True,  # display the output
        model=model_path,  # model path for segmentation
    )

    # Process video
    while cap.isOpened():
        success, im0 = cap.read()

        if not success:
            print("Video frame is empty or video processing has been successfully completed.")
            break

        # Apply segmentation
        results = isegment(im0)

        # Write the processed frame to the output video
        video_writer.write(results.plot_im)

    # Release resources
    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()  # destroy all opened windows

    print(f"✅ Video processing completed. The result is saved to: {output_video_path}")
