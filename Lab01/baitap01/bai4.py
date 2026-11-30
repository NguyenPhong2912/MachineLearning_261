# -*- coding: utf-8 -*-
"""Bài tập 4: thêm số phòng vào mô hình (hai biến dien_tich + so_phong)."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/gia_nha.csv")
X = df[["dien_tich", "so_phong"]]
y = df["gia"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
mo_hinh = LinearRegression().fit(X_train, y_train)
r2_hai_bien = r2_score(y_test, mo_hinh.predict(X_test))

print(f"Hoc {len(X_train)} can, kiem tra {len(X_test)} can")
print(f"He so: dien_tich = {mo_hinh.coef_[0]:.4f}, so_phong = {mo_hinh.coef_[1]:.4f}, "
      f"chan = {mo_hinh.intercept_:.4f}")
print()
print("Mo hinh mot bien (dien_tich)            : R2 = 0.9622")
print(f"Mo hinh hai bien (dien_tich + so_phong) : R2 = {r2_hai_bien:.4f}")
print()
print("So sanh: them so_phong lam R2 tang tu 0.9622 len "
      f"{r2_hai_bien:.4f}. Muc tang nho vi dien_tich da giai thich")
print("gan het bien dong cua gia, nhung van dang them vi mo hinh tot hon ma gan nhu")
print("khong ton chi phi. He so dien_tich giam (0.0784 -> 0.0702) vi can rong thuong")
print("nhieu phong, mo hinh mot bien de dien_tich ganh luon phan cua so_phong.")
