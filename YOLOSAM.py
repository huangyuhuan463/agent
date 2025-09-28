import cv2
import numpy as np
from ultralytics import YOLO, SAM
from util import save_result_image


class Yolo_World_SAM:
    def __init__(self, yolo_model_path, sam_model_path, class_names, save_filename):
        """
        初始化模型和类别，并指定最终保存结果的路径。
        :param yolo_model_path: YOLO 模型路径
        :param sam_model_path: SAM 模型路径
        :param class_names: 要检测的类别列表，如 ["person", "car"]
        :param save_filename: 最终结果图片的保存路径
        """
        self.yolo = YOLO(yolo_model_path)
        self.yolo.set_classes(class_names)
        self.sam = SAM(sam_model_path)
        self.class_names = class_names
        self.color_map = self._generate_color_map(class_names)
        self.save_filename = save_filename  # 保存路径

    def _generate_color_map(self, class_names):
        """
        为每个类别生成浅色系 BGR 颜色。
        """
        np.random.seed(42)
        color_map = {}
        for cls in class_names:
            color = np.random.randint(128, 256, size=3).tolist()
            color_map[cls] = tuple(color)
        return color_map

    def _overlay_masks(self, image, masks, labels, alpha=0.7):
        """
        将每个掩码区域按类别颜色半透明叠加到图像上。
        :param image: 原图 BGR
        :param masks: mask 数组 (N, H, W)
        :param labels: 每个 mask 对应类别
        :param alpha: 半透明强度
        """
        for i, mask in enumerate(masks):
            mask = mask.astype(bool)
            label = labels[i]
            color = self.color_map[label]

            overlay = image.copy()
            overlay[mask] = color
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        return image

    def process_image(self, image_path):
        """
        对一张图像执行检测 + 分割 + 上色，并保存图像到最终指定路径。
        :param image_path: 图像路径
        :return: 最终可视化图像（RGB）
        """
        # Step 1：YOLO 检测
        results = self.yolo.predict(image_path)
        output_image_path = save_result_image(results, filename="temp.jpg",
                                              save_dir="uploads")  # Save the intermediate result image

        # 提取框和标签
        boxes = results[0].boxes.xyxy.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        names = results[0].names
        labels = [names[i] for i in class_ids]

        # Step 2：SAM 分割
        sam_results = self.sam(image_path, device="0", bboxes=boxes.tolist())
        mask_array = sam_results[0].masks.data.cpu().numpy()

        # Step 3：读取图像并上色
        vis_img = cv2.imread(output_image_path)
        vis_img = self._overlay_masks(vis_img, mask_array, labels)

        # Step 4：保存最终结果
        vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)  # 转回BGR格式，适应OpenCV保存
        cv2.imwrite(self.save_filename, vis_img_bgr)  # 保存最终图像

        print(f"✅ 图像已保存至：{self.save_filename}")
        return self.save_filename


class YoloSAM:
    def __init__(self, yolo_model_path, sam_model_path, save_filename):
        """
        初始化模型，并指定最终保存结果的路径。
        :param yolo_model_path: YOLO 模型路径
        :param sam_model_path: SAM 模型路径
        :param save_filename: 最终结果图片的保存路径
        """
        self.yolo = YOLO(yolo_model_path)
        self.sam = SAM(sam_model_path)
        self.save_filename = save_filename  # 保存路径

    def _generate_color_map(self, class_names):
        """
        为每个类别生成浅色系 BGR 颜色。
        """
        np.random.seed(42)
        color_map = {}
        for cls in class_names:
            color = np.random.randint(128, 256, size=3).tolist()
            color_map[cls] = tuple(color)
        return color_map

    def _overlay_masks(self, image, masks, labels, alpha=0.8):
        """
        将每个掩码区域按类别颜色半透明叠加到图像上。
        :param image: 原图 BGR
        :param masks: mask 数组 (N, H, W)
        :param labels: 每个 mask 对应类别
        :param alpha: 半透明强度
        """
        for i, mask in enumerate(masks):
            mask = mask.astype(bool)
            label = labels[i]
            color = self.color_map[label]

            overlay = image.copy()
            overlay[mask] = color
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        return image

    def process_image(self, image_path):
        """
        对一张图像执行检测 + 分割 + 上色，并保存图像到最终指定路径。
        :param image_path: 图像路径
        :return: 最终可视化图像（RGB）
        """
        # Step 1：YOLO 检测
        results = self.yolo.predict(image_path)
        output_image_path = save_result_image(results, filename="temp.jpg", save_dir="uploads")  # 保存中间结果图像

        # 提取框和标签
        boxes = results[0].obb.xyxy.cpu().numpy()
        class_ids = results[0].obb.cls.cpu().numpy().astype(int)
        names = results[0].names

        # 根据检测的 class_ids 生成标签
        labels = [names[i] for i in class_ids]

        # 生成对应的颜色映射，确保color_map包含所有类别
        self.color_map = self._generate_color_map(labels)

        # Step 2：SAM 分割
        sam_results = self.sam(image_path, device="0", bboxes=boxes.tolist(), labels=[0, 1])
        mask_array = sam_results[0].masks.data.cpu().numpy()

        # Step 3：读取图像并上色
        vis_img = cv2.imread(output_image_path)
        vis_img = self._overlay_masks(vis_img, mask_array, labels)

        # Step 4：保存最终结果
        vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)  # 转回BGR格式，适应OpenCV保存
        cv2.imwrite(self.save_filename, vis_img_bgr)  # 保存最终图像

        print(f"✅ 图像已保存至：{self.save_filename}")
        return self.save_filename


