# FANet-Lite: Phân đoạn nhân tế bào trên DSB 2018

Đồ án môn Thị giác máy tính (MAT3562), Trường Đại học Khoa học Tự nhiên – ĐHQG Hà Nội.
Nhóm 23. Sinh viên: Đinh Bảo Triết (23000164). Giảng viên hướng dẫn: Hà Mạnh Toàn.
Báo cáo đầy đủ: [`report/bao_cao.pdf`](report/bao_cao.pdf).

Đồ án gồm hai phần:

- **Tiền xử lý** đưa mọi loại ảnh hiển vi về dạng nhân sáng trên nền tối. Các bước: đảo cực, thu nhỏ về 256×256, chuyển xám, kéo giãn tương phản, CLAHE. Sau đó Otsu tạo mask gợi ý cho mạng.
- **FANet-Lite** là bản rút gọn của FANet ([Tomar et al., 2022](https://github.com/nikhilroxtomar/FANet)):
  - Thay đổi so với FANet: tích chập tách lớp, phóng to bằng bilinear, khối SE với r = 16 và mask mềm.
  - Kích thước: 0.89 triệu tham số, 2.78 GMac (FANet: 7.72 triệu tham số, 20.27 GMac).

![Kiến trúc FANet-Lite](docs/kien_truc.png)

## Kết quả

Đánh giá trên 134 ảnh kiểm tra của Data Science Bowl 2018 (stage 1):

| Cấu hình | Dice | IoU | Precision | Recall |
|---|---|---|---|---|
| Otsu trên ảnh gốc | 0.7389 | 0.6705 | 0.7609 | 0.7435 |
| Otsu sau tiền xử lý | 0.8655 | 0.7880 | 0.8501 | 0.9246 |
| FANet-Lite, dữ liệu gốc | 0.8979 | 0.8263 | 0.8897 | 0.9201 |
| **FANet-Lite, có tiền xử lý** | **0.9045** | **0.8337** | **0.9049** | 0.9132 |

Dice theo loại ảnh (số ảnh trong ngoặc):

| Loại ảnh | Có tiền xử lý | Dữ liệu gốc |
|---|---|---|
| Huỳnh quang (111) | 0.919 | 0.918 |
| Nhuộm màu (18) | 0.881 | 0.877 |
| Brightfield (4) | **0.668** | 0.514 |
| Nhuộm dày đặc (1) | 0.635 | 0.616 |

- Mô hình có tiền xử lý tốt hơn ở 87/134 ảnh (kiểm định Wilcoxon, p = 0.0014).
- Mức tăng tập trung ở ảnh brightfield. Ảnh huỳnh quang vốn đã có nhân sáng trên nền tối nên gần như không đổi.
- Mô hình có tiền xử lý hội tụ nhanh hơn: Dice validation sau epoch 1 là 0.838, so với 0.786 khi dùng dữ liệu gốc.

![Đối chứng tiền xử lý](docs/doi_chung_tien_xu_ly.png)

Vòng phản hồi giúp mô hình ít phụ thuộc vào mask gợi ý ban đầu: sau 5 vòng, Dice đạt 0.88–0.91 với mọi cách khởi tạo.

| Mask gợi ý ban đầu | Dice của mask | Vòng 1 | Vòng 5 |
|---|---|---|---|
| Otsu sau tiền xử lý | 0.866 | 0.905 | 0.904 |
| Mask rỗng | 0.000 | 0.725 | 0.881 |
| Mask đầy | 0.204 | 0.791 | 0.902 |
| Ngẫu nhiên 50% | 0.176 | 0.826 | 0.902 |

Ví dụ dự đoán trên ảnh kiểm tra:

![Ví dụ dự đoán](results/fanet_lite_tien_xu_ly/figs/07_qualitative.png)

## Cấu trúc thư mục

```
notebooks/01_tien_xu_ly.ipynb              Phân tích dữ liệu, sửa nhãn, tiền xử lý, tăng cường ×32
notebooks/02_huan_luyen_fanet_lite.ipynb   Huấn luyện trên 2 GPU (DDP) và đánh giá
notebooks/03_doi_chung_du_lieu_goc.ipynb   Huấn luyện cùng cấu hình trên dữ liệu gốc
src/fanet_lite_model.py                    Định nghĩa FANet-Lite
src/train_ddp.py                           Script huấn luyện (notebook 02 gọi qua torchrun)
src/feedback_ablation.py                   Thí nghiệm khởi tạo mask gợi ý
demo.py                                    Chạy mô hình trên CPU cho một ảnh
results/                                   Checkpoint, chỉ số, hình và dữ liệu kiểm tra đã xử lý
```

## Chạy thử

```bash
pip install torch numpy opencv-python matplotlib
python demo.py --index 5            # ảnh kiểm tra số 5 (0–133)
python demo.py --type brightfield   # huynhquang | nhuom | brightfield | daydac
python demo.py --image anh.png      # ảnh bất kỳ
```

Để huấn luyện lại, chạy lần lượt notebook 01 (CPU) và 02 (2 GPU T4) trên Kaggle với dữ liệu cuộc thi `data-science-bowl-2018`.
