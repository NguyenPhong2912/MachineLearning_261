# -*- coding: utf-8 -*-
"""Bài tập 6: hàm dự đoán giá có cảnh báo ngoại suy."""

W = 0.078367          # hệ số góc của mô hình một biến (mục 5)
B = 0.401752          # hệ số chặn
DIEN_TICH_NHO_NHAT = 35.5
DIEN_TICH_LON_NHAT = 117.5


def du_doan_gia(dien_tich):
    """Trả về giá dự đoán (tỷ đồng); in cảnh báo nếu diện tích nằm ngoài dữ liệu."""
    if dien_tich < DIEN_TICH_NHO_NHAT or dien_tich > DIEN_TICH_LON_NHAT:
        print(f"  CANH BAO: {dien_tich} m2 nam ngoai khoang {DIEN_TICH_NHO_NHAT}-"
              f"{DIEN_TICH_LON_NHAT} m2 cua du lieu, ket qua chi la suy doan keo dai.")
    return W * dien_tich + B


for dien_tich in [60, 80, 200]:
    gia_du_doan = du_doan_gia(dien_tich)
    print(f"Can {dien_tich} m2 -> {gia_du_doan:.3f} ty dong")
