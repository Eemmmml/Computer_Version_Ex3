import math
import sys

import cv2
import numpy as np


class ImageInfo:
    def __init__(self, name, img, position):
        self.name = name
        self.img = img
        self.position = position


def imageBoundingBox(img, M):
    """
    This is a useful helper function that you might choose to implement
    that takes an image, and a transform, and computes the bounding box
    of the transformed image.

    INPUT:
      img: image to get the bounding box of
      M: the transformation to apply to the img
    OUTPUT:
      minX: int for the minimum X value of a corner
      minY: int for the minimum Y value of a corner
      maxX: int for the maximum X value of a corner
      maxY: int for the maximum Y value of a corner
    """
    # TODO 8
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in blend.py not implemented")
    # 获取图像的高度和宽度
    h, w = img.shape[:2]

    # 定义图像的四个角点（齐次坐标）
    corners = np.array(
        [
            [0, 0, 1],  # 左上角
            [w - 1, 0, 1],  # 右上角
            [w - 1, h - 1, 1],  # 右下角
            [0, h - 1, 1],  # 左下角
        ]
    ).T  # 转置为3x4矩阵

    # 应用变换矩阵M
    transformed_corners = M @ corners

    # 转换为非齐次坐标（除以z）
    transformed_corners[0, :] = transformed_corners[0, :] / transformed_corners[2, :]
    transformed_corners[1, :] = transformed_corners[1, :] / transformed_corners[2, :]

    # 计算边界框
    minX = np.min(transformed_corners[0, :])
    minY = np.min(transformed_corners[1, :])
    maxX = np.max(transformed_corners[0, :])
    maxY = np.max(transformed_corners[1, :])
    # TODO-BLOCK-END
    return int(minX), int(minY), int(maxX), int(maxY)


def accumulateBlend(img, acc, M, blendWidth):
    """
    INPUT:
      img: image to add to the accumulator
      acc: portion of the accumulated image where img should be added
      M: the transformation mapping the input image to the accumulator
      blendWidth: width of blending function. horizontal hat function
    OUTPUT:
      modify acc with weighted copy of img added where the first
      three channels of acc record the weighted sum of the pixel colors
      and the fourth channel of acc records a sum of the weights
    """
    # BEGIN TODO 10
    # Fill in this routine
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in blend.py not implemented")
    h_img, w_img = img.shape[:2]
    h_acc, w_acc = acc.shape[:2]

    # 计算 M 的逆矩阵
    M_inv = np.linalg.inv(M)

    # 创建累积图像的坐标网格
    x_acc, y_acc = np.meshgrid(np.arange(w_acc), np.arange(h_acc))

    # 齐次坐标
    ones = np.ones_like(x_acc)
    coords_acc = np.stack([x_acc, y_acc, ones], axis=-1).reshape(-1, 3).T  # 3 x N

    # 反向映射到源图像
    coords_src = M_inv @ coords_acc

    # 齐次坐标归一化
    coords_src[0, :] /= coords_src[2, :]
    coords_src[1, :] /= coords_src[2, :]

    # 重塑为图像形状
    map_x = coords_src[0, :].reshape(h_acc, w_acc).astype(np.float32)
    map_y = coords_src[1, :].reshape(h_acc, w_acc).astype(np.float32)

    # 使用 cv2.remap 进行双线性插值
    remapped_img = cv2.remap(
        img,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # 计算羽化权重
    # 水平方向到边缘的距离
    dist_left = map_x
    dist_right = w_img - 1 - map_x
    dist_x = np.minimum(dist_left, dist_right)

    # 羽化权重
    if blendWidth > 0:
        weight = np.clip(dist_x / blendWidth, 0, 1)
    else:
        weight = np.ones_like(dist_x)

    # 创建有效像素掩码（非黑色且在源图像范围内）
    valid_mask = (map_x >= 0) & (map_x < w_img - 1) & (map_y >= 0) & (map_y < h_img - 1)

    # 检查非黑色像素
    if remapped_img.shape[2] >= 3:
        non_black = np.sum(remapped_img[:, :, :3], axis=2) > 0
    else:
        non_black = remapped_img[:, :, 0] > 0

    valid_mask = valid_mask & non_black

    # 应用权重
    weight = weight * valid_mask.astype(np.float32)

    # 累积
    for c in range(3):
        acc[:, :, c] += weight * remapped_img[:, :, c]
    acc[:, :, 3] += weight
    # TODO-BLOCK-END
    # END TODO


def normalizeBlend(acc):
    """
    INPUT:
      acc: input image whose alpha channel (4th channel) contains
      normalizing weight values
    OUTPUT:
      img: image with r,g,b values of acc normalized
    """
    # BEGIN TODO 11
    # fill in this routine..
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in blend.py not implemented")
    # 获取权重通道
    weight = acc[:, :, 3:4]  # 保持维度为 (h, w, 1)

    # 避免除以零
    weight_safe = np.where(weight > 0, weight, 1)

    # 归一化 RGB 通道
    img = np.zeros((acc.shape[0], acc.shape[1], 3), dtype=np.float32)

    for c in range(3):
        img[:, :, c] = acc[:, :, c] / weight_safe[:, :, 0]

    # 将权重为零的像素设为黑色
    mask = weight[:, :, 0] == 0
    img[mask] = 0

    # 转换为 uint8
    img = np.clip(img, 0, 255).astype(np.uint8)
    # TODO-BLOCK-END
    # END TODO
    return img


def getAccSize(ipv):
    """
    This function takes a list of ImageInfo objects consisting of images and
    corresponding transforms and Returns useful information about the accumulated
    image.

    INPUT:
      ipv: list of ImageInfo objects consisting of image (ImageInfo.img) and transform(image (ImageInfo.position))
    OUTPUT:
      accWidth: Width of accumulator image(minimum width such that all tranformed images lie within acc)
      accHeight: Height of accumulator image(minimum height such that all tranformed images lie within acc)

      channels: Number of channels in the accumulator image
      width: Width of each image(assumption: all input images have same width)
      translation: transformation matrix so that top-left corner of accumulator image is origin
    """

    # Compute bounding box for the mosaic
    minX = sys.maxsize
    minY = sys.maxsize
    maxX = 0
    maxY = 0
    channels = -1
    width = -1  # Assumes all images are the same width
    M = np.identity(3)
    for i in ipv:
        M = i.position
        img = i.img
        _, w, c = img.shape
        if channels == -1:
            channels = c
            width = w

        # BEGIN TODO 9
        # add some code here to update minX, ..., maxY
        # TODO-BLOCK-BEGIN
        # raise Exception("TODO in blend.py not implemented")
        # 调用 imageBoundingBox 获取当前图像变换后的边界框
        imgMinX, imgMinY, imgMaxX, imgMaxY = imageBoundingBox(img, M)

        # 更新全局边界
        minX = min(minX, imgMinX)
        minY = min(minY, imgMinY)
        maxX = max(maxX, imgMaxX)
        maxY = max(maxY, imgMaxY)
        # TODO-BLOCK-END
        # END TODO

    # Create an accumulator image
    accWidth = int(math.ceil(maxX) - math.floor(minX))
    accHeight = int(math.ceil(maxY) - math.floor(minY))
    print("accWidth, accHeight:", (accWidth, accHeight))
    translation = np.array([[1, 0, -minX], [0, 1, -minY], [0, 0, 1]])

    return accWidth, accHeight, channels, width, translation


def pasteImages(ipv, translation, blendWidth, accWidth, accHeight, channels):
    acc = np.zeros((accHeight, accWidth, channels + 1))
    # Add in all the images
    M = np.identity(3)
    for count, i in enumerate(ipv):
        M = i.position
        img = i.img

        M_trans = translation.dot(M)
        accumulateBlend(img, acc, M_trans, blendWidth)

    return acc


def getDriftParams(ipv, translation, width):
    # Add in all the images
    M = np.identity(3)
    for count, i in enumerate(ipv):
        if count != 0 and count != (len(ipv) - 1):
            continue

        M = i.position

        M_trans = translation.dot(M)

        p = np.array([0.5 * width, 0, 1])
        p = M_trans.dot(p)

        # First image
        if count == 0:
            x_init, y_init = p[:2] / p[2]
        # Last image
        if count == (len(ipv) - 1):
            x_final, y_final = p[:2] / p[2]

    return x_init, y_init, x_final, y_final


def computeDrift(x_init, y_init, x_final, y_final, width):
    A = np.identity(3)
    drift = (float)(y_final - y_init)
    # We implicitly multiply by -1 if the order of the images is swapped...
    length = (float)(x_final - x_init)
    A[0, 2] = -0.5 * width
    # Negative because positive y points downwards
    A[1, 0] = -drift / length

    return A


def blendImages(ipv, blendWidth, is360=False, A_out=None):
    """
    INPUT:
      ipv: list of input images and their relative positions in the mosaic
      blendWidth: width of the blending function
    OUTPUT:
      croppedImage: final mosaic created by blending all images and
      correcting for any vertical drift
    """
    accWidth, accHeight, channels, width, translation = getAccSize(ipv)
    acc = pasteImages(ipv, translation, blendWidth, accWidth, accHeight, channels)
    compImage = normalizeBlend(acc)

    # Determine the final image width
    outputWidth = (accWidth - width) if is360 else accWidth
    x_init, y_init, x_final, y_final = getDriftParams(ipv, translation, width)
    # Compute the affine transform
    A = np.identity(3)
    # BEGIN TODO 12
    # fill in appropriate entries in A to trim the left edge and
    # to take out the vertical drift if this is a 360 panorama
    # (i.e. is360 is true)
    # Shift it left by the correct amount
    # Then handle the vertical drift
    # Note: warpPerspective does forward mapping which means A is an affine
    # transform that maps accumulator coordinates to final panorama coordinates
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in blend.py not implemented")
    # 首先，将图像向左移动 width/2（因为第一幅图像的中心是切割线）
    # x' = x - width/2
    A[0, 2] = -width / 2

    # 如果是 360 度全景，需要校正垂直漂移
    if is360:
        # x_init, y_init: 第一幅图像左边缘中心在累积图像中的位置
        # x_final, y_final: 第一幅图像右边缘中心在累积图像中的位置（即最后出现的位置）

        # 垂直漂移量
        drift = y_final - y_init

        # 水平跨度（从左边缘到右边缘）
        horizontal_span = x_final - x_init

        # 计算线性校正系数 a
        # 变换: y' = y + a * x
        # 我们希望在 x = x_init 时 y' = y_init
        # 在 x = x_final 时 y' 也等于 y_init（消除漂移）
        #
        # 由于我们已经将图像左移了 width/2，
        # 新的 x 坐标范围是 [0, outputWidth]
        #
        # 漂移校正: y' = y - (drift / outputWidth) * x'
        # 其中 x' 是移动后的坐标

        if outputWidth > 0:
            a = -drift / outputWidth
        else:
            a = 0

        # 在仿射矩阵中添加剪切变换
        # [1  0  -width/2] [x]   [x - width/2        ]
        # [a  1  0       ] [y] = [a*x + y            ]
        # [0  0  1       ] [1]   [1                  ]
        #
        # 但由于 A 是前向映射（从累积图像到输出图像），
        # 我们需要: y_out = y_acc + a * (x_acc - width/2)
        #         = y_acc + a * x_out (因为 x_out = x_acc - width/2)
        #
        # 所以 A[1, 0] = a 表示 y' = y + a * x'
        A[1, 0] = a
    # TODO-BLOCK-END
    # END TODO

    if A_out is not None:
        A_out[:] = A

    # Warp and crop the composite
    croppedImage = cv2.warpPerspective(
        compImage, A, (outputWidth, accHeight), flags=cv2.INTER_LINEAR
    )

    return croppedImage
