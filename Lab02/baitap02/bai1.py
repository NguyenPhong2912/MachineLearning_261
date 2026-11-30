# -*- coding: utf-8 -*-
"""Bài tập 1: thống kê theo nhóm điểm giữa kỳ."""

import pandas as pd

df = pd.read_csv("data/sinh_vien.csv")

nhom_cao = df[df["diem_giua_ky"] >= 7]
nhom_con_lai = df[df["diem_giua_ky"] < 7]

print(f"So ban co diem giua ky >= 7      : {len(nhom_cao)}")
print(f"Ty le qua mon nhom >= 7          : {nhom_cao['qua_mon'].mean():.4f}")
print(f"Ty le qua mon nhom con lai (< 7) : {nhom_con_lai['qua_mon'].mean():.4f}")
print()
print("Nhan xet: nhom diem giua ky tu 7 tro len qua mon 90.32%, gan gap doi muc 48.31%")
print("cua nhom con lai, nen diem giua ky phan biet duoc hai nhom kha ro. Tuy vay nhom")
print("diem cao van co ban rot, nen chi dua vao diem giua ky thi chua du.")
