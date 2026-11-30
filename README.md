# Học máy ứng dụng — Bài thực hành

| | |
|---|---|
| **Sinh viên** | Nguyễn Thành Phong |
| **Học phần** | Học máy ứng dụng |
| **Giảng viên** | ThS. Nguyễn Thái Anh |
| **Môi trường** | Google Colab / Python 3 (numpy, pandas, matplotlib, scikit-learn) |

---

## 1. Tiến độ

| Tuần | Lab | Chủ đề | Notebook | Bài tập (`.py`) | README | Ảnh chụp kết quả |
|:---:|---|---|:---:|:---:|:---:|:---:|
| 1 | [Lab01](Lab01/) | Hồi quy tuyến tính | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 2 | [Lab02](Lab02/) | Hồi quy logistic | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 3 | [Lab03](Lab03/) | Naive Bayes | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 4 | [Lab04](Lab04/) | K láng giềng gần nhất (KNN) | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 5 | [Lab05](Lab05/) | Cây quyết định và Rừng ngẫu nhiên | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 6 | [Lab06](Lab06/) | Máy vectơ hỗ trợ (SVM) | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 7 | [Lab07](Lab07/) | Đánh giá mô hình | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 8 | [Lab08](Lab08/) | Phân cụm K-Means | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 9 | [Lab09](Lab09/) | Mạng nơ-ron nhiều lớp (MLP) | ✅ | ✅ 6/6 | ✅ | ⬜ |
| 10 | [Lab10](Lab10/) | _(chưa có đề)_ | ⬜ | ⬜ | ⬜ | ⬜ |

Kết quả chính, nhận xét từng bài và checklist chi tiết nằm trong `README.md` của
từng thư mục lab.

## 2. Cấu trúc repo

```
MachineLearning_261/
├── README.md
├── Lab01/ … Lab09/
└── Lab10/            # chờ đề
```

Mỗi thư mục lab theo cùng một bố cục, đúng yêu cầu trong đề:

```
LabXX/
├── README.md         # Nội dung nộp, cách chạy, kết quả chính, nhận xét, checklist
├── LabXX_*.pdf       # Đề bài
├── *.ipynb           # Notebook làm trên Colab (bài giảng + bài tập)
├── code/             # Mã mẫu của phần bài giảng (Lab03 trở đi)
├── baitapXX/         # bai1.py … bai6.py, mỗi bài tập một tệp
├── data/             # Dữ liệu phát kèm bài (không sửa)
└── *.png             # Hình mà bài tập yêu cầu lưu ra
```

## 3. Cách chạy

Luôn chạy từ thư mục gốc của từng lab, không `cd` vào `baitapXX`, vì đường dẫn
dữ liệu trong mã viết là `data/...`:

```
pip install numpy pandas matplotlib scikit-learn
cd Lab05
python baitap05/bai1.py
```

Notebook mở trực tiếp trên Google Colab hoặc Jupyter, chọn `Restart and run all`.

## 4. Quy trình nộp mỗi tuần

1. Làm bài, chạy lại notebook từ đầu để mọi ô đều có kết quả.
2. Mỗi bài tập một tệp `baitapXX/baiN.py`, chạy thử từ thư mục gốc của lab.
3. Chụp màn hình kết quả (thấy cả dòng lệnh lẫn phần in ra), đặt vào `LabXX/anh_chup/`.
4. Điền kết quả và nhận xét vào `LabXX/README.md`, đánh dấu checklist và bảng tiến độ ở trên.
5. `git add LabXX README.md && git commit -m "LabXX: ..." && git push`.

---

_Last check: 30/11/2026_
