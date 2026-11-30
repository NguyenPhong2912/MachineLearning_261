# -*- coding: utf-8 -*-
"""Bài tập 3: hồi quy giá theo tuổi nhà bằng công thức bình phương tối thiểu."""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/gia_nha.csv")
x = df["tuoi_nha"].to_numpy()      # chỉ đổi đúng dòng chọn biến đầu vào
y = df["gia"].to_numpy()

w = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
b = y.mean() - w * x.mean()

print(f"w = {w:.6f}")
print(f"b = {b:.6f}")
print()
print("Giai thich: w am nghia la moi nam tuoi nha tang them thi gia giam khoang")
print(f"{-w:.4f} ty dong, tuc nha cang cu gia cang thap - dung voi truc giac.")
print("Nhung bieu do phan tan cho thay cac diem tan rong, khong bam quanh duong thang")
print("nhu bieu do dien tich. Mot he so co dau dung chua du de ket luan hai dai luong")
print("co quan he chat; phai ve hinh ra xem truoc khi tin vao con so w.")

# Câu hỏi thêm: nhìn biểu đồ phân tán tuổi nhà - giá
plt.scatter(x, y, alpha=0.6, label="60 can ho")
plt.plot([x.min(), x.max()], [w * x.min() + b, w * x.max() + b], "r", label="Duong hoi quy")
plt.xlabel("Tuoi nha (nam)")
plt.ylabel("Gia (ty dong)")
plt.title("Gia can ho theo tuoi nha")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
