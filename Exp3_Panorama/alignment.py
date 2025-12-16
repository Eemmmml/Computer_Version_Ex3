import math
import random

import cv2
import numpy as np

eTranslate = 0
eHomography = 1


def computeHomography(f1, f2, matches, A_out=None):
    """
    Input:
        f1 -- list of cv2.KeyPoint objects in the first image
        f2 -- list of cv2.KeyPoint objects in the second image
        matches -- list of cv2.DMatch objects
            DMatch.queryIdx: The index of the feature in the first image
            DMatch.trainIdx: The index of the feature in the second image
            DMatch.distance: The distance between the two features
        A_out -- ignore this parameter. If computeHomography is needed
                 in other TODOs, call computeHomography(f1,f2,matches)
    Output:
        H -- 2D homography (3x3 matrix)
        Takes two lists of features, f1 and f2, and a list of feature
        matches, and estimates a homography from image 1 to image 2 from the matches.
    """
    num_matches = len(matches)

    # Dimensions of the A matrix in the homogenous linear
    # equation Ah = 0
    num_rows = 2 * num_matches
    num_cols = 9
    A_matrix_shape = (num_rows, num_cols)
    A = np.zeros(A_matrix_shape)

    for i in range(len(matches)):
        m = matches[i]
        (a_x, a_y) = f1[m.queryIdx].pt
        (b_x, b_y) = f2[m.trainIdx].pt

        # BEGIN TODO 2
        # Fill in the matrix A in this loop.
        # Access elements using square brackets. e.g. A[0,0]
        # TODO-BLOCK-BEGIN
        row1 = 2 * i
        row2 = 2 * i + 1

        # 第一行方程: [x1, y1, 1, 0, 0, 0, -x1*x2, -y1*x2, -x2]
        A[row1, 0] = a_x
        A[row1, 1] = a_y
        A[row1, 2] = 1
        A[row1, 3] = 0
        A[row1, 4] = 0
        A[row1, 5] = 0
        A[row1, 6] = -a_x * b_x
        A[row1, 7] = -a_y * b_x
        A[row1, 8] = -b_x

        # 第二行方程: [0, 0, 0, x1, y1, 1, -x1*y2, -y1*y2, -y2]
        A[row2, 0] = 0
        A[row2, 1] = 0
        A[row2, 2] = 0
        A[row2, 3] = a_x
        A[row2, 4] = a_y
        A[row2, 5] = 1
        A[row2, 6] = -a_x * b_y
        A[row2, 7] = -a_y * b_y
        A[row2, 8] = -b_y
        # TODO-BLOCK-END
        # END TODO

    U, s, Vt = np.linalg.svd(A)

    if A_out is not None:
        A_out[:] = A

    # s is a 1-D array of singular values sorted in descending order
    # U, Vt are unitary matrices
    # Rows of Vt are the eigenvectors of A^TA.
    # Columns of U are the eigenvectors of AA^T.

    # Homography to be calculated
    H = np.eye(3)

    # BEGIN TODO 3
    # Fill the homography H with the appropriate elements of the SVD
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in alignment.py not implemented")
    # Vt 的最后一行对应最小奇异值的右奇异向量
    # 这就是 Ah = 0 的最小二乘解
    h = Vt[-1, :]  # 取最后一行，即最小奇异值对应的向量

    # 将 h 重塑为 3x3 矩阵
    H = h.reshape((3, 3))

    # 归一化，使 H[2,2] = 1（如果不为零）
    if H[2, 2] != 0:
        H = H / H[2, 2]
    # TODO-BLOCK-END
    # END TODO

    return H


def alignPair(f1, f2, matches, m, nRANSAC, RANSACthresh):
    """
    Input:
        f1 -- list of cv2.KeyPoint objects in the first image
        f2 -- list of cv2.KeyPoint objects in the second image
        matches -- list of cv2.DMatch objects
            DMatch.queryIdx: The index of the feature in the first image
            DMatch.trainIdx: The index of the feature in the second image
            DMatch.distance: The distance between the two features
        m -- MotionModel (eTranslate, eHomography)
        nRANSAC -- number of RANSAC iterations
        RANSACthresh -- RANSAC distance threshold

    Output:
        M -- inter-image transformation matrix
        Repeat for nRANSAC iterations:
            Choose a minimal set of feature matches.
            Estimate the transformation implied by these matches
            count the number of inliers.
        For the transformation with the maximum number of inliers,
        compute the least squares motion estimate using the inliers,
        and return as a transformation matrix M.
    """

    # BEGIN TODO 4
    # Write this entire method.  You need to handle two types of
    # motion models, pure translations (m == eTranslation) and
    # full homographies (m == eHomography).  However, you should
    # only have one outer loop to perform the RANSAC code, as
    # the use of RANSAC is almost identical for both cases.

    # Your homography handling code should call compute_homography.
    # This function should also call get_inliers and, at the end,
    # least_squares_fit.
    # TODO-BLOCK-BEGIN
    # raise Exception("TODO in alignment.py not implemented")
    import random

    best_inliers = []
    best_M = np.eye(3)

    # 根据运动模型确定最小样本数
    if m == eTranslate:
        min_samples = 1
    elif m == eHomography:
        min_samples = 4
    else:
        raise Exception("Error: Invalid motion model.")

    # RANSAC 迭代
    for iteration in range(nRANSAC):
        # 随机选择最小数量的匹配对
        if len(matches) < min_samples:
            break

        sample_indices = random.sample(range(len(matches)), min_samples)
        sample_matches = [matches[i] for i in sample_indices]

        # 根据运动模型估计变换矩阵
        if m == eTranslate:
            # 平移变换：只需要一个匹配对
            match = sample_matches[0]
            (x1, y1) = f1[match.queryIdx].pt
            (x2, y2) = f2[match.trainIdx].pt

            M_candidate = np.eye(3)
            M_candidate[0, 2] = x2 - x1  # u = x2 - x1
            M_candidate[1, 2] = y2 - y1  # v = y2 - y1

        elif m == eHomography:
            # 单应映射：需要四个匹配对
            M_candidate = computeHomography(f1, f2, sample_matches)

        # 获取内点
        inliers = getInliers(f1, f2, matches, M_candidate, RANSACthresh)

        # 更新最佳结果
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_M = M_candidate

    # 使用最大内点集合进行最小二乘拟合
    if len(best_inliers) > 0:
        M = leastSquaresFit(f1, f2, matches, m, best_inliers)
    else:
        M = best_M
    # TODO-BLOCK-END
    # END TODO
    return M


def getInliers(f1, f2, matches, M, RANSACthresh):
    """
    Input:
        f1 -- list of cv2.KeyPoint objects in the first image
        f2 -- list of cv2.KeyPoint objects in the second image
        matches -- list of cv2.DMatch objects
            DMatch.queryIdx: The index of the feature in the first image
            DMatch.trainIdx: The index of the feature in the second image
            DMatch.distance: The distance between the two features
        M -- inter-image transformation matrix
        RANSACthresh -- RANSAC distance threshold

    Output:
        inlier_indices -- inlier match indices (indexes into 'matches')

        Transform the matched features in f1 by M.
        Store the match index of features in f1 for which the transformed
        feature is within Euclidean distance RANSACthresh of its match
        in f2.
        Return the array of the match indices of these features.
    """

    inlier_indices = []

    for i in range(len(matches)):
        # BEGIN TODO 5
        # Determine if the ith matched feature f1[id1], when transformed
        # by M, is within RANSACthresh of its match in f2.
        # If so, append i to inliers
        # TODO-BLOCK-BEGIN
        # raise Exception("TODO in alignment.py not implemented")
        m = matches[i]
        # 获取图像1中的特征点坐标
        (x1, y1) = f1[m.queryIdx].pt
        # 获取图像2中的特征点坐标
        (x2, y2) = f2[m.trainIdx].pt

        # 将图像1中的点用齐次坐标表示
        p1 = np.array([x1, y1, 1.0])

        # 用变换矩阵 M 变换点
        p1_transformed = M @ p1

        # 转换为非齐次坐标（除以第三个分量）
        if p1_transformed[2] != 0:
            p1_transformed_x = p1_transformed[0] / p1_transformed[2]
            p1_transformed_y = p1_transformed[1] / p1_transformed[2]
        else:
            p1_transformed_x = p1_transformed[0]
            p1_transformed_y = p1_transformed[1]

        # 计算欧几里德距离
        distance = np.sqrt((p1_transformed_x - x2) ** 2 + (p1_transformed_y - y2) ** 2)

        # 如果距离小于阈值，则为内点
        if distance < RANSACthresh:
            inlier_indices.append(i)
        # TODO-BLOCK-END
        # END TODO

    return inlier_indices


def leastSquaresFit(f1, f2, matches, m, inlier_indices):
    """
    Input:
        f1 -- list of cv2.KeyPoint objects in the first image
        f2 -- list of cv2.KeyPoint objects in the second image
        matches -- list of cv2.DMatch objects
            DMatch.queryIdx: The index of the feature in the first image
            DMatch.trainIdx: The index of the feature in the second image
            DMatch.distance: The distance between the two features
        m -- MotionModel (eTranslate, eHomography)
        inlier_indices -- inlier match indices (indexes into 'matches')

    Output:
        M - transformation matrix

        Compute the transformation matrix from f1 to f2 using only the
        inliers and return it.
    """

    # This function needs to handle two possible motion models,
    # pure translations (eTranslate)
    # and full homographies (eHomography).

    M = np.eye(3)

    if m == eTranslate:
        # For spherically warped images, the transformation is a
        # translation and only has two degrees of freedom.
        # Therefore, we simply compute the average translation vector
        # between the feature in f1 and its match in f2 for all inliers.

        u = 0.0
        v = 0.0

        for i in range(len(inlier_indices)):
            # BEGIN TODO 6
            # Use this loop to compute the average translation vector
            # over all inliers.
            # TODO-BLOCK-BEGIN
            # raise Exception("TODO in alignment.py not implemented")
            idx = inlier_indices[i]
            m = matches[idx]

            # 获取匹配点对的坐标
            (x1, y1) = f1[m.queryIdx].pt
            (x2, y2) = f2[m.trainIdx].pt

            # 累加平移向量
            u += x2 - x1
            v += y2 - y1
            # TODO-BLOCK-END
            # END TODO

        u /= len(inlier_indices)
        v /= len(inlier_indices)

        M[0, 2] = u
        M[1, 2] = v

    elif m == eHomography:
        # BEGIN TODO 7
        # Compute a homography M using all inliers.
        # This should call computeHomography.
        # TODO-BLOCK-BEGIN
        # raise Exception("TODO in alignment.py not implemented")
        # 从所有内点中提取匹配对
        inlier_matches = [matches[idx] for idx in inlier_indices]

        # 使用所有内点计算单应矩阵
        M = computeHomography(f1, f2, inlier_matches)
    # TODO-BLOCK-END
    # END TODO

    else:
        raise Exception("Error: Invalid motion model.")

    return M
