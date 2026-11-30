# -*- coding: utf-8 -*-
"""Bài tập 1: lọc ra nhóm căn hộ lớn (diện tích > 100 m2)."""

import pandas as pd

df = pd.read_csv("data/gia_nha.csv")

nhom_lon = df[df["dien_tich"] > 100]
so_can_lon = len(nhom_lon)
gia_tb_nhom_lon = nhom_lon["gia"].mean()

print(f"So can co dien tich > 100 m2 : {so_can_lon}")
print(f"Gia trung binh nhom do       : {gia_tb_nhom_lon:.4f} ty dong")
print(f"Gia trung binh ca 60 can     : {df['gia'].mean():.4f} ty dong")
print()
print("Nhan xet: nhom can lon chi chiem 10/60 can nhung gia trung binh cao hon han")
print("mat bang chung, dung voi xu huong di len o bieu do dien tich - gia.")
print("Tuy vay 10 can la co mau nho, chua du de ket luan chac chan ve phan khuc nay.")
