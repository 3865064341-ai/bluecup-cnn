# -*- coding: utf-8 -*-
"""蝴蝶分类 —— 可视化演示界面（基础第 6 条）

上传一张蝴蝶照片，显示最可能的 3 个种类及其置信度。

    pip install gradio
    python demo.py

用的是 test.py 里已经验证过的模型加载和预测函数，不重复写一遍。
"""
import numpy as np
from PIL import Image
import gradio as gr

from test import load_model, load_classes, predict_probs, SIZE, MODEL_PATH

W, ARCH = load_model()
CLASSES = load_classes()
print(f"模型已加载: {MODEL_PATH}")
print(f"网络结构  : {'ResNet-14' if ARCH == 'resnet14' else '普通卷积'}")
print(f"类别数    : {len(CLASSES)}   输入尺寸: {SIZE}x{SIZE}")


def predict(img):
    """img 是 gradio 传进来的 PIL 图片"""
    if img is None:
        return {}

    # 预处理必须和训练时完全一样：转 RGB → 缩放到 SIZE → 除以 255
    x = np.asarray(img.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32) / 255.0
    x = x[None, ...]                                  # (1, SIZE, SIZE, 3)

    prob = predict_probs(x, W, ARCH)[0]               # (100,)
    top3 = np.argsort(prob)[::-1][:3]
    return {CLASSES[i]: float(prob[i]) for i in top3}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传蝴蝶图片"),
    outputs=gr.Label(num_top_classes=3, label="预测结果（前 3 名及置信度）"),
    title="蝴蝶种类识别",
    description=f"上传一张蝴蝶照片，模型会给出最可能的 3 个种类及对应置信度。"
                f"共 {len(CLASSES)} 个类别。",
    examples=None,
)

if __name__ == "__main__":
    demo.launch()
