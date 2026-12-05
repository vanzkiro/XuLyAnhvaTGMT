
# -*- coding: utf-8 -*-
"""

GT là bán tự động (không phải người tô tay); đã kiểm tra bằng cách vẽ đường bao chồng lên ảnh
(file *_gt_kiemtra.png). Quy ước GT: vật thể = 255 (trắng), nền = 0 (đen).

Chạy:  python tao_gt_anh_that.py --out anh_that
Yêu cầu: pip install scikit-image scipy opencv-python numpy
"""
import argparse
import os
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import data, filters, segmentation, morphology


def xoa_vat_nho(mask, dien_tich_toi_thieu):
    """Loại các mảng nhỏ hơn dien_tich_toi_thieu pixel (tương thích nhiều phiên bản scikit-image)."""
    try:
        return morphology.remove_small_objects(mask, max_size=dien_tich_toi_thieu - 1)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size=dien_tich_toi_thieu)


def gt_dong_xu(im):
    """GT đồng xu: watershed trên bản đồ biên Sobel với điểm đánh dấu nền (<30) và vật thể (>150)."""
    elev = filters.sobel(im)
    markers = np.zeros_like(im, dtype=int)
    markers[im < 30] = 1
    markers[im > 150] = 2
    seg = segmentation.watershed(elev, markers)
    m = ndi.binary_fill_holes(seg == 2)
    m = xoa_vat_nho(m, 300)
    return ndi.binary_fill_holes(m).astype(np.uint8)


def gt_trang_sach(im):
    """GT trang sách: chia ảnh cho nền (ước lượng bằng phép đóng) rồi Otsu."""
    bg = cv2.morphologyEx(im, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    bg = cv2.GaussianBlur(bg, (0, 0), 6).astype(np.float32)
    norm = np.clip(im.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    gt = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 3:           # bỏ đốm 1-2 pixel
            gt[lab == i] = 1
    return gt


def ve_kiem_tra(im, gt, he_so):
    """Ảnh kiểm tra: phóng to, vẽ đường bao GT màu đỏ."""
    big = cv2.resize(im, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_CUBIC)
    vis = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    gb = cv2.resize(gt, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(gb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cs, -1, (0, 0, 255), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="anh_that")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    coins = data.coins()
    page = data.page()
    cv2.imwrite(os.path.join(a.out, "coins.png"), coins)
    cv2.imwrite(os.path.join(a.out, "page.png"), page)

    g1 = gt_dong_xu(coins)
    g2 = gt_trang_sach(page)
    cv2.imwrite(os.path.join(a.out, "coins_gt.png"), g1 * 255)
    cv2.imwrite(os.path.join(a.out, "page_gt.png"), g2 * 255)
    cv2.imwrite(os.path.join(a.out, "coins_gt_kiemtra.png"), ve_kiem_tra(coins, g1, 2))
    cv2.imwrite(os.path.join(a.out, "page_gt_kiemtra.png"), ve_kiem_tra(page, g2, 3))
    n1 = cv2.connectedComponents(g1)[0] - 1
    n2 = cv2.connectedComponents(g2, connectivity=8)[0] - 1
    print(f"Đã tạo trong '{a.out}': coins ({n1} vùng), page ({n2} mảng chữ).")


if __name__ == "__main__":
    main()
