# -*- coding: utf-8 -*-
"""Bài tập 2: vẽ hàm sigmoid, lưu thành sigmoid.png."""

import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """Ép một số thực bất kỳ về khoảng từ 0 tới 1."""
    return 1 / (1 + np.exp(-z))


z = np.linspace(-8, 8, 200)
plt.plot(z, sigmoid(z), label="sigmoid(z) = 1 / (1 + e^(-z))")
plt.axhline(0.5, c="grey", ls="--", label="muc 0.5")
plt.axvline(0, c="crimson", ls=":", label="z = 0")
plt.xlabel("z")
plt.ylabel("sigmoid(z)")
plt.title("Do thi ham sigmoid")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("sigmoid.png", dpi=150, bbox_inches="tight")
plt.show()
print("Da luu sigmoid.png")
