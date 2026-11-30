# -*- coding: utf-8 -*-
"""Bài tập 3: dự đoán cho một bạn cụ thể bằng mô hình một biến."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/sinh_vien.csv")
mo_hinh = LogisticRegression().fit(df[["gio_on"]], df["qua_mon"])
W = float(mo_hinh.coef_[0][0])
B = float(mo_hinh.intercept_[0])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def du_doan(gio, nguong=0.5):
    """In z, xác suất qua môn và nhãn theo ngưỡng cho một số giờ ôn."""
    z = W * gio + B
    xac_suat = sigmoid(z)
    nhan = int(xac_suat >= nguong)
    print(f"  {gio:6.2f} gio   z = {z:+.4f}   xac suat = {xac_suat:.4f}   nhan = {nhan}")


print(f"Mo hinh: w = {W:.6f}, b = {B:.6f}, moc 0.5 tai {-B / W:.4f} gio")
for gio in [3, 8, 12.89, 18, 26]:
    du_doan(gio)
print()
print("Giai thich: xac suat bang 0.5 khi z = w*x + b = 0, tuc x = -b/w = 12.8937 gio.")
print("12.89 gio gan nhu trung moc do nen z ~ 0 va sigmoid(0) = 0.5. No ra 0.4996 chu")
print("khong dung 0.5000 vi 12.89 nam duoi moc that 0.0037 gio, nen nhan theo nguong")
print("0.5 la 0 du mo hinh thuc chat dang phan van nam muoi - nam muoi.")
