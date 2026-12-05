# Phân đoạn ảnh bằng Adaptive Thresholding

Môn: Xử lý ảnh và thị giác máy tính. Chương trình cài đặt ngưỡng cục bộ (Mean, Gaussian) tự viết, kết hợp lọc
Gaussian hoặc trung vị trước phân đoạn, so sánh với Otsu trên ảnh chiếu sáng không đồng đều, và đánh giá
độ chính xác vùng cùng chất lượng đường bao khi có ảnh tham chiếu (GT).

Báo cáo đầy đủ: `BaoCao_PhanDoanAnh_AdaptiveThresholding.docx`.

## Cài đặt

Python 3.10 trở lên (đã chạy thử trên Python 3.12).

```
pip install -r requirements.txt
```

`scikit-image` và `scipy` chỉ cần cho `tao_gt_anh_that.py`. Chương trình chính chỉ cần OpenCV, NumPy, Matplotlib.

## Cách chạy

Chạy trong thư mục này.

```
# 1) Ảnh tổng hợp có chiếu sáng không đều (GT tạo sẵn), kết quả vào results/
python adaptive_threshold_seg.py

# 2) Ảnh đồng xu có GT (vật thể SÁNG trên nền tối)
python adaptive_threshold_seg.py --image anh_that/coins.png --gt anh_that/coins_gt.png --block 101 --C 5 --ksize 5 --bright-objects --tol 3 --out kq_coins

# 3) Ảnh trang sách có GT (chữ TỐI trên nền sáng)
python adaptive_threshold_seg.py --image anh_that/page.png --gt anh_that/page_gt.png --block 25 --C 10 --ksize 3 --out kq_page

# 4) Ảnh của bạn (không có --gt thì chỉ xuất hình tổng quan, không có số liệu)
python adaptive_threshold_seg.py --image anh_cua_ban.jpg --block 51 --C 10

# Kiểm thử đơn vị (11 ca)
python kiem_thu_don_vi.py

# Tạo lại ảnh thật và GT bán tự động
python tao_gt_anh_that.py --out anh_that

# Vẽ lại các hình minh họa của báo cáo
python ve_hinh_minh_hoa.py
```

## Tham số của adaptive_threshold_seg.py

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--image` | không | Ảnh đầu vào (xám hoặc màu). Bỏ trống thì dùng ảnh tổng hợp |
| `--gt` | không | Ảnh tham chiếu: vật thể trắng (> 127), nền đen. Không có thì bỏ qua đánh giá |
| `--block` | 151 | Cỡ cửa sổ cục bộ (số lẻ). Khoảng 1,5 đến 2 lần vật thể lớn nhất |
| `--C` | 10 | Hằng số trừ khỏi trung bình cục bộ |
| `--ksize` | 5 | Cỡ nhân lọc Gaussian/trung vị (số lẻ) |
| `--tol` | 2 | Dung sai biên (pixel) khi tính Boundary F1 |
| `--bright-objects` | tắt | Bật khi vật thể sáng trên nền tối |
| `--out` | results | Thư mục lưu kết quả |

Kết quả: `metrics.csv` (9 cấu hình: 3 bộ lọc × Otsu, Local-mean, Local-gaussian), `fig1_overview.png`,
`fig2_contours_errors.png` (khi có GT).

## Cấu trúc thư mục

```
adaptive_threshold_seg.py   chương trình chính
tao_gt_anh_that.py          tạo ảnh thật và GT bán tự động
kiem_thu_don_vi.py          11 ca kiểm thử đơn vị
ve_hinh_minh_hoa.py         vẽ hình minh họa của báo cáo
requirements.txt
anh_that/                   coins.png, coins_gt.png, page.png, page_gt.png, ảnh kiểm tra GT
  kq_coins/, kq_page/       kết quả hai ảnh thật
results/                    kết quả ảnh tổng hợp
hinh_minh_hoa/              hình minh họa trong báo cáo
BaoCao_PhanDoanAnh_AdaptiveThresholding.docx
```

## Lưu ý

- Quy ước GT: vật thể màu trắng, nền màu đen, cùng kích thước với ảnh. GT bị đảo màu sẽ cho IoU rất thấp
  (chương trình không tự phát hiện).
- GT của ảnh đồng xu và trang sách được tạo bán tự động (không phải người tô tay), đã kiểm tra bằng ảnh `*_gt_kiemtra.png`.
- Ngưỡng cục bộ dùng bản trung bình cục bộ tự cài đặt (ảnh tích phân, Gaussian tách hai lượt); OpenCV chỉ dùng cho
  lọc tiền xử lý, Otsu, đánh giá đường bao và làm chuẩn đối chiếu trong kiểm thử.
