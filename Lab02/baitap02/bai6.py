# -*- coding: utf-8 -*-
"""Bài tập 6: đổi lớp dương sang rớt môn (lớp 0) rồi chấm lại."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X, y = df[["gio_on"]], df["qua_mon"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)
mo_hinh = LogisticRegression().fit(X_train, y_train)
y_pred = mo_hinh.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("Lop duong       Precision   Recall")
for lop, ten_lop in [(1, "qua mon (1)"), (0, "rot mon (0)")]:
    pre = precision_score(y_test, y_pred, pos_label=lop)
    rec = recall_score(y_test, y_pred, pos_label=lop)
    print(f"{ten_lop:14s}   {pre:.4f}     {rec:.4f}")
print()
print(f"Lop 0: precision = TN / (TN + FN) = {tn} / ({tn} + {fn}) = {tn / (tn + fn):.4f}")
print(f"       recall    = TN / (TN + FP) = {tn} / ({tn} + {fp}) = {tn / (tn + fp):.4f}")
print()
print("Giai thich: mo hinh va 30 du doan khong doi, chi doi cau hoi. Khi lop duong la")
print("rot mon, vai tro bon o hoan doi: TN thanh 'TP moi', FN thanh 'FP moi', FP thanh")
print("'FN moi'. Recall lop 0 = 0.75 nghia la cu 4 ban rot thi mo hinh bo sot 1, trong")
print("khi recall lop 1 la 0.9444 - nhin rieng lop qua mon se danh gia qua lac quan.")
print("Vi vay khi bao cao phai noi ro dang tinh cho lop nao.")
