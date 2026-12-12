# -*- coding: utf-8 -*-
"""全 GPU 训练器 —— 把增强、卷积栈、全连接、Adam 全部放在显卡上

支持 3 层或 4 层卷积（n_conv 参数）。4 层是在 conv3 的池化之后再加一层
conv4（3×3，128→128），用来做「加深能不能提升准确率」的对照实验。

数据流：
    CPU                          GPU
    ─────────────────────────────────────────────────────
    X_train[bidx]  ──3.1MB──▶   [增强] ─▶ 卷积栈 ─▶ GAP ─▶ 全连接 ─▶ softmax
                                                                      │
    loss / 准确率  ◀──25KB──────  prob                                   │
    y_onehot       ──25KB────▶                                          ▼
                                全连接反向 ─▶ 卷积栈反向 ─▶ Adam（权重留显存）
"""
import numpy as np

import cuda_accel as ca

F32 = np.float32

AUG_BRIGHT = 0.20
AUG_CONTRAST = 0.20
AUG_CROP = 0.125


class GpuTrainer:
    """管理显存里的权重、Adam 状态，以及一次训练/推理的完整流程"""

    def __init__(self, conv_shapes, fc_shapes, num_classes, lr=0.001,
                 img_size=64, fc_in=128, hid=128, n_conv=3):
        ca.init()
        self.num_classes = num_classes
        self.lr = lr
        self.img_size = img_size
        self.fc_in = fc_in
        self.hid = hid
        self.n_conv = n_conv
        self.step = 0

        self.p, self.m, self.v = {}, {}, {}
        for name, shape in list(conv_shapes) + list(fc_shapes):
            self.p[name] = ca.zeros_dev(shape)
            self.m[name] = ca.zeros_dev(shape)
            self.v[name] = ca.zeros_dev(shape)
        self.order = [n for n, _ in list(conv_shapes) + list(fc_shapes)]

    # ------------------------------------------------------------------
    def push_weights(self, host_dict):
        for name in self.order:
            if name in host_dict and host_dict[name] is not None:
                self.p[name] = ca.to_dev(host_dict[name])

    def pull_weights(self):
        return {name: ca.to_host(self.p[name]) for name in self.order}

    # ------------------------------------------------------------------
    def forward(self, xb_np, augment=False):
        """返回 (prob_numpy (B,NC), state)"""
        B = len(xb_np)
        P = self.p

        if augment:
            d_raw = ca.to_dev(xb_np)
            k = np.random.uniform(1 - AUG_BRIGHT, 1 + AUG_BRIGHT, B).astype(F32)
            c = np.random.uniform(1 - AUG_CONTRAST, 1 + AUG_CONTRAST, B).astype(F32)
            s = int(self.img_size * (1 - AUG_CROP))
            lim = self.img_size - s + 1
            h0 = np.random.randint(0, lim, B).astype(np.int32)
            w0 = np.random.randint(0, lim, B).astype(np.int32)
            d_xb, _ = ca.augment(d_raw, k, c, h0, w0, AUG_CROP)
        else:
            d_xb = ca.to_dev(xb_np)

        # ---- 卷积栈：前三层固定 ----
        o1, c1 = ca.conv_forward(d_xb, P['conv1_w'], P['conv1_b'], 1, 1)
        ca.relu_(o1)
        p1, k1 = ca.maxpool_forward(o1, 2, 2)

        o2, c2 = ca.conv_forward(p1, P['conv2_w'], P['conv2_b'], 1, 1)
        ca.relu_(o2)
        p2, k2 = ca.maxpool_forward(o2, 2, 2)

        o3, c3 = ca.conv_forward(p2, P['conv3_w'], P['conv3_b'], 1, 1)
        ca.relu_(o3)
        p3, k3 = ca.maxpool_forward(o3, 2, 2)

        # ---- 可选的第四层 ----
        o4 = c4 = k4 = None
        if self.n_conv == 4:
            o4, c4 = ca.conv_forward(p3, P['conv4_w'], P['conv4_b'], 1, 1)
            ca.relu_(o4)
            p4, k4 = ca.maxpool_forward(o4, 2, 2)
            d_gap, gs = ca.gap_forward(p4)
        else:
            d_gap, gs = ca.gap_forward(p3)

        # ---- 全连接 ----
        d_a1 = ca.matmul(d_gap, P['W1'], (B, self.hid), "nn")
        ca.add_bias_(d_a1, P['b1'], rows=B, cols=self.hid)
        ca.relu_(d_a1)

        d_z2 = ca.matmul(d_a1, P['W2'], (B, self.num_classes), "nn")
        ca.add_bias_(d_z2, P['b2'], rows=B, cols=self.num_classes)
        d_prob = ca.softmax_(d_z2)

        ca.sync()
        prob = ca.to_host(d_prob, (B, self.num_classes))

        state = dict(o1=o1, c1=c1, k1=k1, o2=o2, c2=c2, k2=k2,
                     o3=o3, c3=c3, k3=k3, o4=o4, c4=c4, k4=k4,
                     gs=gs, d_gap=d_gap, d_a1=d_a1, d_prob=d_prob, B=B)
        return prob, state

    # ------------------------------------------------------------------
    def backward_and_step(self, state, yb_onehot_np):
        P = self.p
        B = state["B"]
        NC = self.num_classes

        # ---- 全连接反向 ----
        d_yh = ca.to_dev(yb_onehot_np)
        d_dz2 = state["d_prob"]
        ca.sub_scale_(d_dz2, d_yh, 1.0 / B)

        g_W2 = ca.matmul(state["d_a1"], d_dz2, (self.hid, NC), "tn")
        g_b2 = ca.colsum(d_dz2)
        d_da1 = ca.matmul(d_dz2, P['W2'], (B, self.hid), "nt")

        ca.relu_backward_(d_da1, state["d_a1"])
        g_W1 = ca.matmul(state["d_gap"], d_da1, (self.fc_in, self.hid), "tn")
        g_b1 = ca.colsum(d_da1)
        d_dgap = ca.matmul(d_da1, P['W1'], (B, self.fc_in), "nt")

        # ---- 卷积栈反向 ----
        dp_last = ca.gap_backward(d_dgap, state["gs"])

        if self.n_conv == 4:
            dr4 = ca.maxpool_backward(dp_last, state["k4"])
            ca.relu_backward_(dr4, state["o4"])
            dp3, g_w4, g_b4 = ca.conv_backward(dr4, state["c4"])
        else:
            dp3, g_w4, g_b4 = dp_last, None, None

        dr3 = ca.maxpool_backward(dp3, state["k3"])
        ca.relu_backward_(dr3, state["o3"])
        dp2, g_w3, g_b3 = ca.conv_backward(dr3, state["c3"])

        dr2 = ca.maxpool_backward(dp2, state["k2"])
        ca.relu_backward_(dr2, state["o2"])
        dp1, g_w2c, g_b2c = ca.conv_backward(dr2, state["c2"])

        dr1 = ca.maxpool_backward(dp1, state["k1"])
        ca.relu_backward_(dr1, state["o1"])
        _, g_w1c, g_b1c = ca.conv_backward(dr1, state["c1"])

        # ---- Adam（全在显存里）----
        self.step += 1
        bc1 = 1.0 - 0.9 ** self.step
        bc2 = 1.0 - 0.999 ** self.step
        grads = {
            'conv1_w': g_w1c, 'conv1_b': g_b1c,
            'conv2_w': g_w2c, 'conv2_b': g_b2c,
            'conv3_w': g_w3, 'conv3_b': g_b3,
            'W1': g_W1, 'b1': g_b1, 'W2': g_W2, 'b2': g_b2,
        }
        if self.n_conv == 4:
            grads['conv4_w'] = g_w4
            grads['conv4_b'] = g_b4
        for name, dg in grads.items():
            ca.adam_(self.p[name], dg, self.m[name], self.v[name], self.lr, bc1, bc2)
        ca.sync()

    def zero_adam(self):
        for name in self.order:
            self.m[name] = ca.zeros_dev(self.p[name].shape)
            self.v[name] = ca.zeros_dev(self.p[name].shape)
