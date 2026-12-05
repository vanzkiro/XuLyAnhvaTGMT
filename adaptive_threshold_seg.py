
# -*- coding: utf-8 -*-
"""
Cách chạy:
  python adaptive_threshold_seg.py                      # dùng ảnh tổng hợp
  python adaptive_threshold_seg.py --image anh_that/coins.png --gt anh_that/coins_gt.png --block 101 --C 5 --ksize 5 --bright-objects --tol 3 --out kq_coins
 python adaptive_threshold_seg.py --image anh_that/page.png --gt anh_that/page_gt.png --block 25 --C 10 --ksize 3 --out kq_page
 python adaptive_threshold_seg.py --image anh_cua_ban.jpg --block 51 --C 10 --ksize 5 --out kq_anh_moi
 python adaptive_threshold_seg.py --image anh_that/mme.png --block 51 --C 10 --ksize 5 --bright-objects --out kq_anh_no_gt
Yêu cầu: pip install opencv-python numpy matplotlib
"""
import argparse
import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 1. ẢNH TỔNG HỢP: vật thể + chiếu sáng không đồng đều + nhiễu
# ----------------------------------------------------------------------
def make_synthetic(size=(400, 600), noise_sigma=8, seed=0):
    """Trả về (ảnh xám, mặt nạ GT). Vật thể tối trên nền sáng."""
    rng = np.random.default_rng(seed)
    h, w = size
    gt = np.zeros((h, w), np.uint8)

    cv2.putText(gt, "Adaptive", (20, 110), cv2.FONT_HERSHEY_DUPLEX, 3.0, 255, 6, cv2.LINE_AA)
    cv2.putText(gt, "Threshold", (20, 220), cv2.FONT_HERSHEY_DUPLEX, 2.6, 255, 6, cv2.LINE_AA)
    cv2.circle(gt, (110, 320), 45, 255, -1)
    cv2.rectangle(gt, (200, 280), (330, 360), 255, -1)
    cv2.ellipse(gt, (450, 320), (70, 35), 20, 0, 360, 255, -1)
    cv2.line(gt, (520, 250), (580, 380), 255, 7)
    gt = (gt > 127).astype(np.uint8)

    base = np.full((h, w), 215.0)             # nền sáng
    base[gt == 1] = 120.0                     # vật thể tối vừa phải
    # Chiếu sáng không đều: gradient ngang + dọc + vùng tối kiểu "bóng đổ"
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 1.0 - 0.75 * (xx / w) ** 1.2 - 0.10 * (yy / h)
    illum *= 1.0 - 0.25 * np.exp(-(((xx - 450) ** 2) + ((yy - 80) ** 2)) / (2 * 80 ** 2))
    img = base * np.clip(illum, 0.15, 1.0)
    img += rng.normal(0, noise_sigma, img.shape)   # nhiễu Gaussian
    sp = rng.random(img.shape)                      # nhiễu muối tiêu nhẹ
    img[sp < 0.004] = 0
    img[sp > 0.996] = 255
    return np.clip(img, 0, 255).astype(np.uint8), gt


# ----------------------------------------------------------------------
# 2. TIỀN XỬ LÝ
# ----------------------------------------------------------------------
def preprocess(gray, mode="gaussian", ksize=5):
    if mode == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if mode == "median":
        return cv2.medianBlur(gray, ksize)
    return gray.copy()


# ----------------------------------------------------------------------
# 3. NGƯỠNG CỤC BỘ TỰ CÀI ĐẶT
# ----------------------------------------------------------------------
def box_mean_manual(f, block):
    """Trung bình cục bộ b×b TỰ CÀI ĐẶT bằng ảnh tích phân (integral image).
    Tổng một cửa sổ = S[y+b,x+b] - S[y,x+b] - S[y+b,x] + S[y,x]  -> O(N), không phụ thuộc b."""
    r = block // 2
    p = np.pad(f.astype(np.float64), r, mode="edge")      # nhân đôi điểm biên (BORDER_REPLICATE)
    S = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    S[1:, 1:] = p.cumsum(axis=0).cumsum(axis=1)           # ảnh tích phân
    h, w = f.shape
    tong = (S[block:block + h, block:block + w] - S[0:h, block:block + w]
            - S[block:block + h, 0:w] + S[0:h, 0:w])
    return (tong / (block * block)).astype(np.float32)


def gaussian_kernel_1d(block, sigma=None):
    """Nhân Gaussian 1 chiều, chuẩn hóa tổng = 1. sigma mặc định theo công thức của OpenCV."""
    if sigma is None:
        sigma = 0.3 * ((block - 1) * 0.5 - 1) + 0.8
    x = np.arange(block) - block // 2
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def gaussian_mean_manual(f, block):
    """Trung bình cục bộ có trọng số Gaussian TỰ CÀI ĐẶT.
    Nhân Gaussian tách được thành 2 lượt 1 chiều (theo hàng rồi theo cột) -> O(N·b)."""
    r = block // 2
    k = gaussian_kernel_1d(block)
    h, w = f.shape
    p = np.pad(f.astype(np.float64), r, mode="edge")
    ngang = np.zeros((h + 2 * r, w))
    for i in range(block):                                # lượt 1: theo hàng
        ngang += k[i] * p[:, i:i + w]
    ket_qua = np.zeros((h, w))
    for i in range(block):                                # lượt 2: theo cột
        ket_qua += k[i] * ngang[i:i + h, :]
    return ket_qua.astype(np.float32)


def _local_mean(f, block, method):
    # Bản tự cài đặt, không dùng cv2.boxFilter / cv2.GaussianBlur
    if method == "mean":
        return box_mean_manual(f, block)
    return gaussian_mean_manual(f, block)


def local_threshold(gray, block=31, C=10.0, method="gaussian", dark_objects=True):
    """
    Tính bản đồ ngưỡng T(x,y) và mặt nạ nhị phân (1 = vật thể).
      mean     : T = trung bình cục bộ (cửa sổ hộp)    - C
      gaussian : T = trung bình cục bộ (trọng số Gauss) - C
    dark_objects=True  -> vật thể là vùng tối: mask = gray < T
    dark_objects=False -> vật thể là vùng sáng: mask = gray > m + C (đối xứng)
    """
    assert block % 2 == 1 and block >= 3, "block phải là số lẻ >= 3"
    f = gray.astype(np.float32)
    m = _local_mean(f, block, method)
    T = m - C if dark_objects else m + C
    mask = (f < T) if dark_objects else (f > T)
    return mask.astype(np.uint8), T


def otsu_threshold(gray, dark_objects=True):
    """Otsu toàn cục (OpenCV). Trả về (mask, ngưỡng)."""
    flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
    t, bw = cv2.threshold(gray, 0, 1, flag + cv2.THRESH_OTSU)
    return bw.astype(np.uint8), t


# ----------------------------------------------------------------------
# 4. ĐÁNH GIÁ
# ----------------------------------------------------------------------
def region_metrics(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = np.sum(p & g); tn = np.sum(~p & ~g)
    fp = np.sum(p & ~g); fn = np.sum(~p & g)
    eps = 1e-9
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    return {
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Precision": prec,
        "Recall": rec,
        "F1_Dice": 2 * prec * rec / (prec + rec + eps),
        "IoU": tp / (tp + fp + fn + eps),
    }


def boundary(mask):
    """Điểm biên 1-pixel của mặt nạ."""
    m = mask.astype(np.uint8)
    er = cv2.erode(m, np.ones((3, 3), np.uint8))
    return (m - er).astype(bool)


def boundary_metrics(pred, gt, tol=2):
    bp, bg = boundary(pred), boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        return {"Boundary_P": 0, "Boundary_R": 0, "Boundary_F1": 0,
                "Hausdorff": np.nan, "HD95": np.nan}
    # khoảng cách từ mỗi pixel tới điểm biên gần nhất
    d_to_gt = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 5)
    d_to_pr = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 5)
    d_p2g = d_to_gt[bp]   # pred -> GT
    d_g2p = d_to_pr[bg]   # GT -> pred
    P = np.mean(d_p2g <= tol)
    R = np.mean(d_g2p <= tol)
    F = 2 * P * R / (P + R + 1e-9)
    return {
        "Boundary_P": P, "Boundary_R": R, "Boundary_F1": F,
        "Hausdorff": max(d_p2g.max(), d_g2p.max()),
        "HD95": max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)),
    }


def contour_stats(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return len(cnts), cnts


def evaluate(pred, gt, tol=2):
    r = region_metrics(pred, gt)
    r.update(boundary_metrics(pred, gt, tol))
    n_pred, _ = contour_stats(pred)
    n_gt, _ = contour_stats(gt)
    r["N_contours_pred"] = n_pred
    r["N_contours_gt"] = n_gt
    return r


# ----------------------------------------------------------------------
# 5. VẼ KẾT QUẢ
# ----------------------------------------------------------------------
def overlay_contours(gray, mask, gt=None):
    """Vẽ đường bao dự đoán (đỏ), nếu có GT thì vẽ thêm GT (xanh lá)."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if gt is not None:
        _, cg = contour_stats(gt)
        cv2.drawContours(vis, cg, -1, (0, 200, 0), 1)
    _, cp = contour_stats(mask)
    cv2.drawContours(vis, cp, -1, (255, 0, 0), 1)
    return vis


def error_map(pred, gt):
    """Xanh dương: FN (sót), đỏ: FP (thừa), trắng: đúng vật thể, đen: đúng nền."""
    p, g = pred.astype(bool), gt.astype(bool)
    out = np.zeros(pred.shape + (3,), np.uint8)
    out[p & g] = (255, 255, 255)
    out[p & ~g] = (255, 0, 0)
    out[~p & g] = (0, 0, 255)
    return out


# ----------------------------------------------------------------------
# 6. CHƯƠNG TRÌNH CHÍNH
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="ảnh đầu vào (xám/màu)")
    ap.add_argument("--gt", help="ảnh tham chiếu (vật thể > 0)")
    ap.add_argument("--block", type=int, default=151, help="kích thước cửa sổ cục bộ (lẻ)")
    ap.add_argument("--C", type=float, default=10, help="hằng số trừ khỏi trung bình cục bộ")
    ap.add_argument("--ksize", type=int, default=5, help="cỡ nhân lọc (lẻ)")
    ap.add_argument("--tol", type=float, default=2, help="dung sai biên (pixel)")
    ap.add_argument("--bright-objects", action="store_true", help="vật thể sáng trên nền tối")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dark = not a.bright_objects

    # ---- nạp dữ liệu
    if a.image:
        gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"Không đọc được ảnh: {a.image}")
        gt = None
        if a.gt:
            g = cv2.imread(a.gt, cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise SystemExit(f"Không đọc được GT: {a.gt}")
            if g.shape != gray.shape:
                g = cv2.resize(g, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
            gt = (g > 127).astype(np.uint8)
    else:
        gray, gt = make_synthetic()
        cv2.imwrite(os.path.join(a.out, "synthetic_input.png"), gray)
        cv2.imwrite(os.path.join(a.out, "synthetic_gt.png"), gt * 255)
        print("Dùng ảnh tổng hợp (chiếu sáng không đồng đều).")

    # ---- kiểm chứng bản cài đặt tự viết với cv2.adaptiveThreshold
    ref = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, a.block, a.C)
    mine, _ = local_threshold(gray, a.block, a.C, "mean", dark_objects=True)
    if dark:
        diff = np.mean(ref != mine) * 100
        print(f"[Kiểm chứng] Sai khác với cv2.adaptiveThreshold (mean): {diff:.3f}% pixel "
              "(chủ yếu do làm tròn)")

    # ---- các cấu hình thí nghiệm
    experiments = {}
    for fname in ["none", "gaussian", "median"]:
        pre = preprocess(gray, fname, a.ksize)
        # Otsu
        m, t = otsu_threshold(pre, dark)
        experiments[f"Otsu | {fname}"] = (m, pre, None)
        # Local
        for meth in ["mean", "gaussian"]:
            m, T = local_threshold(pre, a.block, a.C, meth, dark_objects=dark)
            experiments[f"Local-{meth} | {fname}"] = (m, pre, T)

    # ---- đánh giá
    rows = []
    if gt is not None:
        for name, (m, _, _) in experiments.items():
            r = evaluate(m, gt, a.tol)
            r["Method"] = name
            rows.append(r)
        cols = ["Method", "Accuracy", "Precision", "Recall", "F1_Dice", "IoU",
                "Boundary_F1", "Hausdorff", "HD95", "N_contours_pred", "N_contours_gt"]
        with open(os.path.join(a.out, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols})

        print("\n{:<28s}{:>9s}{:>8s}{:>8s}{:>8s}{:>10s}{:>8s}{:>6s}".format(
            "Phương pháp", "Acc", "Prec", "Rec", "IoU", "BoundF1", "HD95", "#Cnt"))
        print("-" * 85)
        for r in sorted(rows, key=lambda r: -r["IoU"]):
            print("{:<28s}{:>9.4f}{:>8.4f}{:>8.4f}{:>8.4f}{:>10.4f}{:>8.2f}{:>6d}".format(
                r["Method"], r["Accuracy"], r["Precision"], r["Recall"], r["IoU"],
                r["Boundary_F1"], r["HD95"], r["N_contours_pred"]))
        best = max(rows, key=lambda r: r["IoU"])
        print(f"\n=> Tốt nhất theo IoU: {best['Method']} (IoU = {best['IoU']:.4f})")

    # ---- Hình 1: Otsu vs Local trên ảnh gốc (có nhiễu, lọc Gaussian)
    key_otsu, key_loc = "Otsu | gaussian", "Local-gaussian | gaussian"
    pre = experiments[key_otsu][1]
    _, t_otsu = otsu_threshold(pre, dark)
    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    ax = ax.ravel()
    ax[0].imshow(gray, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Ảnh gốc (chiếu sáng không đều)")
    ax[1].imshow(gt if gt is not None else np.zeros_like(gray), cmap="gray"); ax[1].set_title("Ảnh tham chiếu (GT)")
    ax[2].hist(gray.ravel(), 128, color="gray")
    ax[2].axvline(t_otsu, color="r", label=f"Otsu T={t_otsu:.0f}")
    ax[2].legend(); ax[2].set_title("Histogram mức xám và ngưỡng Otsu")
    ax[3].imshow(experiments[key_loc][2], cmap="viridis"); ax[3].set_title("Bản đồ ngưỡng cục bộ T(x,y)")
    ax[4].imshow(experiments[key_otsu][0], cmap="gray"); ax[4].set_title("Otsu (toàn cục)")
    ax[5].imshow(experiments[key_loc][0], cmap="gray"); ax[5].set_title("Local Gaussian")
    ax[6].imshow(experiments["Local-mean | gaussian"][0], cmap="gray"); ax[6].set_title("Local Mean")
    ax[7].imshow(experiments["Local-mean | median"][0], cmap="gray"); ax[7].set_title("Local Mean + lọc trung vị")
    for x in ax: x.axis("off") if x is not ax[2] else None
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig1_overview.png"), dpi=130); plt.close()

    # ---- Hình 2: bản đồ lỗi + đường bao (cần GT)
    if gt is not None:
        names = [key_otsu, key_loc, "Local-mean | median"]
        fig, ax = plt.subplots(2, 3, figsize=(15, 8))
        for j, nme in enumerate(names):
            m = experiments[nme][0]
            ax[0, j].imshow(overlay_contours(gray, m, gt)); ax[0, j].set_title(f"{nme}\nđường bao: đỏ=dự đoán, xanh=GT")
            ax[1, j].imshow(error_map(m, gt))
            r = next(x for x in rows if x["Method"] == nme)
            ax[1, j].set_title(f"Lỗi: đỏ=FP, xanh dương=FN | IoU={r['IoU']:.3f}, BF1={r['Boundary_F1']:.3f}")
            ax[0, j].axis("off"); ax[1, j].axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig2_contours_errors.png"), dpi=130); plt.close()

    print(f"\nĐã lưu kết quả vào thư mục: {a.out}/")


if __name__ == "__main__":
    main()
