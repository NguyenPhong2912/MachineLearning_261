# -*- coding: utf-8 -*-
"""Bài tập 5: thử hai tốc độ học khác cho gradient descent (200 vòng).

Chạy: python baitap01/bai5.py            -> chạy cả hai tốc độ học 0.001 và 1.02
      python baitap01/bai5.py 0.5        -> chạy một tốc độ học tuỳ chọn
"""

import sys

import pandas as pd

df = pd.read_csv("data/gia_nha.csv")
x_goc = df["dien_tich"].to_numpy()
y = df["gia"].to_numpy()

# Chuẩn hoá x như b6_gradient_descent.py
x_tb, x_sd = x_goc.mean(), x_goc.std()
x = (x_goc - x_tb) / x_sd
n = len(x)
so_vong = 200


def gradient_descent(toc_do_hoc):
    """Chạy so_vong vòng, in MSE ở một số vòng, trả về MSE ở vòng cuối."""
    w = b = 0.0
    print(f"--- toc_do_hoc = {toc_do_hoc}, so_vong = {so_vong} ---")
    for vong in range(1, so_vong + 1):
        chenh_lech = (w * x + b) - y
        w -= toc_do_hoc * (2 / n) * (chenh_lech * x).sum()
        b -= toc_do_hoc * (2 / n) * chenh_lech.sum()
        mse = (((w * x + b) - y) ** 2).mean()
        if vong in (1, 10, 50, 100, 200):
            print(f"  vong {vong:3d}   MSE = {mse:.4f}")
    return mse


cac_toc_do = [float(a) for a in sys.argv[1:]] or [0.001, 1.02]
ket_qua = {lr: gradient_descent(lr) for lr in cac_toc_do}

print()
for lr, mse in ket_qua.items():
    print(f"toc_do_hoc = {lr:<6}  MSE o vong 200 = {mse:.4f}")
print("(Tai lieu: toc_do_hoc = 0.1 cho MSE = 0.1790)")
print()
print("Giai thich: 0.001 buoc qua ngan nen sau 200 vong van chua toi day, MSE con lon.")
print("1.02 buoc qua dai nen moi vong nhay qua day sang suon ben kia va ra xa hon,")
print("sai so tang theo cap so nhan thanh con so khong lo. Day la ket qua dung,")
print("khong phai may hong.")
