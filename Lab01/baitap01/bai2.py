# -*- coding: utf-8 -*-
"""Bài tập 2: vẽ biểu đồ phân tán giá theo số phòng, lưu thành bai2.png."""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/gia_nha.csv")

plt.scatter(df["so_phong"], df["gia"], alpha=0.6)
plt.xlabel("So phong ngu")
plt.ylabel("Gia (ty dong)")
plt.title("Gia can ho theo so phong ngu")
plt.xticks([1, 2, 3, 4])
plt.grid(alpha=0.3)
plt.savefig("bai2.png", dpi=150)     # lưu TRƯỚC khi show, nếu không sẽ ra tệp trắng
plt.show()

thong_ke_phong = df.groupby("so_phong")["gia"].agg(["count", "mean", "min", "max"]).round(2)
print(thong_ke_phong)
print()
print("Nhan xet: gia trung binh tang dan theo so phong, nhung cac diem xep thanh bon cot")
print("doc va chong lan nhau (can 2 phong co the dat hon can 3 phong), nen so phong")
print("chi giup doan gia mot cach rat tho so voi dien tich.")
