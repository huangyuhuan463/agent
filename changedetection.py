import cv2
import numpy as np


def image_histogram_match(target_img, src_img):
    # calculate the histograms of the source and target images
    src_hist = cv2.calcHist([src_img], [0], None, [256], [0, 256])
    src_hist = cv2.normalize(src_hist, src_hist, 0, 255, cv2.NORM_MINMAX)
    target_hist = cv2.calcHist([target_img], [0], None, [256], [0, 256])
    target_hist = cv2.normalize(target_hist, target_hist, 0, 255, cv2.NORM_MINMAX)
    # Calculate the cumulative distribution function of the source image and the target image
    src_cdf = src_hist.cumsum()
    target_cdf = target_hist.cumsum()
    src_cdf = src_hist.cumsum()
    target_cdf = target_hist.cumsum()
    # Scales the cumulative distribution function of the source image to a range of [ 0, 255 ]
    src_cdf = np.uint8(255 * src_cdf / src_cdf[-1])
    # Calculate the mapping relationship between the source image and the target image
    map = np.zeros((256, 1), dtype=np.uint8)
    for i in range(256):
        j = 0
        while j < 256 and src_cdf[i] > target_cdf[j]:
            j += 1
        if j == 256:
            map[i] = 255
        else:
            map[i] = j
    # The mapping relationship is applied to the source image to generate the matched image.
    matched_img = map[src_img]
    return matched_img

def rgb2gray(img):
    h, w, c = img.shape
    if (c == 3):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        return img[:, :, 0]


def change_detection(image_path1, image_path2, output_path='result.jpg', thresh=80):
    """
    基于灰度差分的变化检测，可视化变化方向（蓝色=变亮，红色=变暗）

    参数：
        image_path1: str，第一张图像路径（T1）
        image_path2: str，第二张图像路径（T2）
        output_path: str，输出图像路径（默认保存为 result.jpg）
        thresh: int，变化检测的阈值（默认 80）

    返回：
        result_img: 检测结果图像（BGR格式）
    """
    img1 = cv2.imread(image_path1)
    img2 = cv2.imread(image_path2)

    if img1 is None or img2 is None:
        raise FileNotFoundError("输入图像读取失败，请检查路径是否正确")

    # 灰度图
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 差分图
    diff1 = cv2.absdiff(gray2, gray1)
    diff2 = cv2.absdiff(gray1, gray2)

    # 分离通道
    if img2.shape[2] == 3:
        blue, green, red = img2[:, :, 0], img2[:, :, 1], img2[:, :, 2]
    else:
        blue = green = red = gray2.copy()

    # 应用阈值映射变化
    blue = blue.copy()
    red = red.copy()
    blue[diff1 > thresh] = 255  # 变亮区域标蓝
    red[diff2 > thresh] = 255   # 变暗区域标红

    # 合并通道并保存
    result_img = cv2.merge((blue, green, red))
    cv2.imwrite(output_path, result_img)

    return result_img