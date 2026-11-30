# -*- coding: utf-8 -*-
"""Bài tập 4: tự tính accuracy, precision, recall, F1 từ TP, TN, FP, FN."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X, y = df[["gio_on"]], df["qua_mon"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)
mo_hinh = LogisticRegression().fit(X_train, y_train)
y_pred = mo_hinh.predict(X_test)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TP = {tp}, TN = {tn}, FP = {fp}, FN = {fn}")
print()

tong = tp + tn + fp + fn
accuracy = (tp + tn) / tong
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

tai_lieu = {"Accuracy": 0.8667, "Precision": 0.8500, "Recall": 0.9444, "F1": 0.8947}
tu_tinh = {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1": f1}
print("Thuoc do    Tu tinh   Tai lieu   Khop?")
for ten, gia_tri in tu_tinh.items():
    print(f"{ten:10s}  {gia_tri:.4f}    {tai_lieu[ten]:.4f}     {round(gia_tri, 4) == tai_lieu[ten]}")
print()
print("Giai thich:")
print(f"- Accuracy = (TP + TN) / tong = ({tp} + {tn}) / {tong}: ty le doan dung tren ca tap.")
print(f"- Precision = TP / (TP + FP) = {tp} / {tp + fp}: trong cac ban mo hinh NOI se qua,")
print("  bao nhieu ban qua that. Mau so la nhung gi mo hinh noi.")
print(f"- Recall = TP / (TP + FN) = {tp} / {tp + fn}: trong cac ban THAT SU qua, mo hinh")
print("  tim ra bao nhieu. Mau so la nhung gi co that.")
print("- F1 la trung binh dieu hoa cua precision va recall nen bi keo ve phia so nho hon.")
