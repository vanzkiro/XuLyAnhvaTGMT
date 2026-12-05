
# -*- coding: utf-8 -*-
"""Kiểm thử đơn vị cho adaptive_threshold_seg.py: đối chiếu với các ví dụ tính tay trong báo cáo.
Chạy:  python kiem_thu_don_vi.py"""
import sys
import numpy as np
import cv2
import adaptive_threshold_seg as A

KQ = []


def ca(ma, mo_ta, ham):
    """Chạy một ca kiểm thử; ghi nhận Đạt / Không đạt."""
    try:
        thong_tin = ham()
        KQ.append((ma, mo_ta, "ĐẠT", thong_tin or ""))
    except Exception as e:          # AssertionError hoặc lỗi khác
        KQ.append((ma, mo_ta, "KHÔNG ĐẠT", f"{type(e).__name__}: {e}"))


MANH = np.array([[200, 198, 195, 190, 188],
                 [199, 120, 118, 185, 186],
                 [197, 122, 115, 184, 183],
                 [196, 194, 193, 182, 181],
                 [195, 192, 190, 180, 179]], np.uint8)


def u1():
    mask, T = A.local_threshold(MANH, 3, 10, "mean")
    assert abs(T[2, 2] - 147.0) < 1e-3 and mask[2, 2] == 1
    assert abs(T[1, 3] - 161.5556) < 1e-2 and mask[1, 3] == 0
    return f"T(A) = {T[2,2]:.2f}, T(B) = {T[1,3]:.2f}; A = vật thể, B = nền"


def u2():
    mask, T = A.local_threshold(MANH, 3, 10, "gaussian")
    m = T[2, 2] + 10
    assert abs(m - 147.21) < 0.02 and mask[2, 2] == 1
    return f"m_G(A) = {m:.2f}; A = vật thể"


def u3():
    """Bản tự cài đặt so với boxFilter / GaussianBlur của OpenCV (chỉ dùng làm chuẩn đối chiếu)."""
    def sai_lech(f, b):
        sg = 0.3 * ((b - 1) * 0.5 - 1) + 0.8
        d1 = np.abs(A.box_mean_manual(f, b) - cv2.boxFilter(f, -1, (b, b), borderType=cv2.BORDER_REPLICATE)).max()
        d2 = np.abs(A.gaussian_mean_manual(f, b) - cv2.GaussianBlur(f, (b, b), sg, borderType=cv2.BORDER_REPLICATE)).max()
        return d1, d2
    rng = np.random.default_rng(1)
    d1, d2 = sai_lech(rng.integers(0, 256, (40, 50)).astype(np.float32), 7)
    anh, _ = A.make_synthetic(seed=0)
    e1, e2 = sai_lech(anh.astype(np.float32), 151)
    assert max(d1, d2, e1, e2) < 1e-3
    return (f"ảnh ngẫu nhiên b = 7: Mean {d1:.5f}, Gaussian {d2:.5f}; "
            f"ảnh tổng hợp b = 151: Mean {e1:.5f}, Gaussian {e2:.5f} (mức xám)")


def u4():
    m1, _ = A.local_threshold(MANH, 3, 10, "mean", dark_objects=True)
    m2, _ = A.local_threshold(255 - MANH, 3, 10, "mean", dark_objects=False)
    assert np.array_equal(m1, m2)
    return "vật thể tối trên ảnh gốc = vật thể sáng trên ảnh đảo"


def u5():
    p = np.array([[120, 118, 255], [122, 115, 121], [119, 117, 120]], np.uint8)
    med = A.preprocess(p, "median", 3)[1, 1]
    tb = float(p.mean())
    assert med == 120 and abs(tb - 134.1) < 0.05
    return f"trung vị = {med}, trung bình = {tb:.1f}"


def u6():
    dem = [4, 6, 2, 1, 1, 3, 7, 6]
    img = np.repeat(np.arange(8, dtype=np.uint8), dem).reshape(5, 6)
    _, t = A.otsu_threshold(img, dark_objects=False)
    assert t == 3
    return f"ngưỡng Otsu = {t:.0f} (khớp ví dụ tính tay)"


def u7():
    gt = np.zeros((10, 10), np.uint8); gt[0:2, :] = 1
    pr = np.zeros((10, 10), np.uint8); pr[0, :] = 1; pr[1, :8] = 1; pr[2, :4] = 1
    r = A.region_metrics(pr, gt)
    assert abs(r["Accuracy"] - 0.94) < 1e-9 and abs(r["Precision"] - 18 / 22) < 1e-6
    assert abs(r["Recall"] - 0.9) < 1e-6 and abs(r["IoU"] - 0.75) < 1e-6
    return f"Acc {r['Accuracy']:.3f}, Prec {r['Precision']:.3f}, Rec {r['Recall']:.3f}, F1 {r['F1_Dice']:.3f}, IoU {r['IoU']:.3f}"


def u8():
    gt = np.zeros((100, 100), np.uint8); gt[30:60, 30:60] = 1
    b0 = A.boundary_metrics(gt, gt, 2)
    gl = np.roll(gt, 1, axis=1); b1 = A.boundary_metrics(gl, gt, 2)
    gx = np.roll(gt, 5, axis=1); b5 = A.boundary_metrics(gx, gt, 2)
    gan = lambda x, y: abs(x - y) < 1e-6          # dung sai vì công thức F1 có hằng số chống chia 0 (1e-9)
    assert gan(b0["Boundary_F1"], 1.0) and b0["Hausdorff"] == 0
    assert gan(b1["Boundary_F1"], 1.0) and gan(b5["Boundary_F1"], 0.5) and gan(b5["Hausdorff"], 5.0)
    return f"giống nhau: BF1 = 1; lệch 1 px: BF1 = {b1['Boundary_F1']:.2f}; lệch 5 px: BF1 = {b5['Boundary_F1']:.2f}, HD = {b5['Hausdorff']:.1f}"


def u9():
    m = np.zeros((60, 60), np.uint8)
    for x in (5, 25, 45):
        m[10:20, x:x + 10] = 1
    n, _ = A.contour_stats(m)
    assert n == 3
    return "đếm đúng 3 đường bao"


def u10():
    i1, g1 = A.make_synthetic(seed=0); i2, g2 = A.make_synthetic(seed=0)
    assert i1.shape == (400, 600) and np.array_equal(i1, i2) and np.array_equal(g1, g2)
    assert A.contour_stats(g1)[0] == 22
    return "ảnh 600×400, GT có 22 đường bao, tái lập được theo seed"


def u11():
    try:
        A.local_threshold(MANH, 4, 10, "mean")
    except AssertionError:
        return "từ chối block chẵn"
    raise AssertionError("không từ chối block chẵn")


if __name__ == "__main__":
    for ma, mo_ta, h in [("U1", "Ngưỡng Mean tại 2 điểm của ví dụ 5×5", u1), ("U2", "Ngưỡng Gaussian tại điểm A của ví dụ 5×5", u2),
                         ("U3", "Bản tự cài đặt so với boxFilter/GaussianBlur của OpenCV", u3), ("U4", "Đối xứng vật thể tối / sáng", u4),
                         ("U5", "Lọc trung vị loại nhiễu 255 (ví dụ tính tay)", u5), ("U6", "Otsu trên histogram ví dụ (t = 3)", u6),
                         ("U7", "Chỉ số vùng trên ví dụ TP=18, FP=4, FN=2, TN=76", u7), ("U8", "Boundary F1 và Hausdorff khi biên lệch", u8),
                         ("U9", "Đếm đường bao", u9), ("U10", "Ảnh tổng hợp: kích thước, GT, tái lập", u10), ("U11", "Từ chối block chẵn", u11)]:
        ca(ma, mo_ta, h)
    for ma, mo_ta, kq, tt in KQ:
        print(f"{ma:4s} {kq:10s} {mo_ta} | {tt}")
    dat = sum(1 for k in KQ if k[2] == "ĐẠT")
    print(f"Tổng: {dat}/{len(KQ)} ca đạt")
    sys.exit(0 if dat == len(KQ) else 1)
