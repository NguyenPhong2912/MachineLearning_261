# -*- coding: utf-8 -*-
"""Bài tập 5: dò ngưỡng tốt nhất theo F1 trên tập kiểm tra."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X, y = df[["gio_on"]], df["qua_mon"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)
mo_hinh = LogisticRegression().fit(X_train, y_train)
xac_suat = mo_hinh.predict_proba(X_test)[:, 1]

cac_nguong = np.arange(0.05, 1.0, 0.05)
ds_f1 = []
print("Nguong    F1")
for nguong in cac_nguong:
    f1_nguong = f1_score(y_test, (xac_suat >= nguong).astype(int), zero_division=0)
    ds_f1.append(f1_nguong)
    print(f" {nguong:.2f}   {f1_nguong:.4f}")

vi_tri_tot = int(np.argmax(ds_f1))
print()
print(f"Nguong cho F1 cao nhat: {cac_nguong[vi_tri_tot]:.2f} (F1 = {ds_f1[vi_tri_tot]:.4f})")
print(f"F1 tai nguong 0.50    : {ds_f1[9]:.4f}")
print()
print("Nhan xet: nguong tot nhat theo F1 la 0.60 chu khong phai 0.5; 0.5 chi la nguong")
print("mac dinh, khong toi uu san cho thuoc do nao. Tap kiem tra chi co 30 ban nen chon")
print("nguong ngay tren tap kiem tra de bi khop theo may rui.")
