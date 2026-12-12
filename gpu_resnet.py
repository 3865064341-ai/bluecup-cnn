# -*- coding: utf-8 -*-
"""ResNet-14 的全 GPU 训练器

结构和 resnet14.py（numpy 参考实现）一一对应，参数命名也一致，方便逐层对拍。

数据流：
    CPU                        GPU
    ─────────────────────────────────────────────
    X_train[bidx] ─3.1MB─▶  stem ─┬─ block×6 ─ GAP ─ FC ─ softmax
                                  │                        │
    loss/准确率 ◀──25KB─────────── prob                      │
    y_onehot    ──25KB────▶                                ▼
                             FC 反向 ◀─ GAP⁻¹ ◀─ block 反向 ◀─ stem 反向
                                          ↓
                                    Adam（全部留在显存）
"""
# 让输出在任何控制台都不崩（cmd.exe 是 GBK，遇到 ✓ ✅ 这类字符会抛
# UnicodeEncodeError 直接中断程序）。errors="replace" 表示编码不了的字符显示成 ?。
import sys as _sys
try:
    _sys.stdout.reconfigure(errors="replace")
    _sys.stderr.reconfigure(errors="replace")
except Exception:
    pass
import numpy as np

import cuda_accel as ca

F32 = np.float32


def layer_plan(base=16):
    """返回 [(块名, 输入通道, 输出通道, stride, 是否需要 shortcut), ...]"""
    plan = []
    cin = base
    for si in range(3):
        cout = base * (2 ** si)
        stride = 1 if si == 0 else 2
        for bi in range(2):
            ci = cin if bi == 0 else cout
            st = stride if bi == 0 else 1
            need_s = (bi == 0) and (ci != cout or st != 1)
            plan.append((f's{si+1}b{bi+1}', ci, cout, st, need_s))
        cin = cout
    return plan


def he_conv(shape):
    KH, KW, C, F = shape
    return (np.random.randn(*shape) * np.sqrt(2.0 / (KH * KW * C))).astype(F32)


class GpuResNet14:
    """管理 ResNet-14 的全部显存参数、BN 状态、Adam 状态"""

    def __init__(self, n_class=100, base=16, lr=0.001, img_size=128, wd=0.0):
        ca.init()
        self.wd = wd
        self.base = base
        self.n_class = n_class
        self.lr = lr
        self.img_size = img_size
        self.plan = layer_plan(base)
        self.step = 0

        self.p = {}          # 可训练参数（conv 权重、BN gamma/beta、fc）
        self.stats = {}      # BN 的滑动均值/方差（不训练，但要存）
        self.m = {}          # Adam 一阶矩
        self.v = {}          # Adam 二阶矩
        self._zero = {}      # 零偏置缓存

        C_out = base * 4

        # ---- stem ----
        self._add(f'stem_w', he_conv((3, 3, 3, base)))
        self._add_bn('stem', base)

        # ---- 6 个残差块 ----
        for name, ci, co, st, need_s in self.plan:
            self._add(f'{name}_w1', he_conv((3, 3, ci, co)))
            self._add_bn(name, co, '1')
            self._add(f'{name}_w2', he_conv((3, 3, co, co)))
            self._add_bn(name, co, '2')
            if need_s:
                self._add(f'{name}_ws', he_conv((1, 1, ci, co)))

        # ---- 全连接 ----
        self._add('fc_w', (np.random.randn(C_out, n_class) *
                           np.sqrt(2.0 / C_out)).astype(F32))
        self._add('fc_b', np.zeros((1, n_class), F32))

    # ------------------------------------------------------------------
    def _add(self, name, host_arr):
        d = ca.to_dev(host_arr)
        self.p[name] = d
        self.m[name] = ca.zeros_dev(host_arr.shape)
        self.v[name] = ca.zeros_dev(host_arr.shape)

    def _add_bn(self, name, C, idx=''):
        """BN 参数。命名必须和 resnet14.py 完全一致，否则对拍时对不上键：
             numpy: {name}_g{idx} / {name}_be{idx} / {name}_rm{idx} / {name}_rv{idx}"""
        self.p[f'{name}_g{idx}'] = ca.to_dev(np.ones(C, F32))
        self.p[f'{name}_be{idx}'] = ca.to_dev(np.zeros(C, F32))
        self.m[f'{name}_g{idx}'] = ca.zeros_dev((C,))
        self.m[f'{name}_be{idx}'] = ca.zeros_dev((C,))
        self.v[f'{name}_g{idx}'] = ca.zeros_dev((C,))
        self.v[f'{name}_be{idx}'] = ca.zeros_dev((C,))
        self.stats[f'{name}_rm{idx}'] = ca.zeros_dev((C,))
        self.stats[f'{name}_rv{idx}'] = ca.to_dev(np.ones(C, F32))

    def zeros(self, n):
        d = self._zero.get(n)
        if d is None:
            d = ca.to_dev(np.zeros(n, F32))
            self._zero[n] = d
        return d

    def _bn_state(self, name, idx=''):
        return ca.BnState(self.p[f'{name}_g{idx}'], self.p[f'{name}_be{idx}'],
                          self.stats[f'{name}_rm{idx}'], self.stats[f'{name}_rv{idx}'])

    # ------------------------------------------------------------------
    def forward(self, xb_np, training=True):
        """返回 (prob_numpy, cache)"""
        B = len(xb_np)
        d_x = ca.to_dev(xb_np)
        P = self.p

        # ---- stem: conv(s2) → BN → ReLU ----
        c, cstem = ca.conv_forward(d_x, P['stem_w'], self.zeros(self.base), 2, 1)
        n, bnc = ca.bn_forward(c, self._bn_state('stem'), training)
        h = ca.relu_(n)

        blocks = []
        for name, ci, co, st, need_s in self.plan:
            # 第一个 conv
            c1, cc1 = ca.conv_forward(h, P[f'{name}_w1'], self.zeros(co), st, 1)
            n1, b1 = ca.bn_forward(c1, self._bn_state(name, '1'), training)
            r1 = ca.relu_(n1)

            # 第二个 conv
            c2, cc2 = ca.conv_forward(r1, P[f'{name}_w2'], self.zeros(co), 1, 1)
            n2, b2 = ca.bn_forward(c2, self._bn_state(name, '2'), training)

            # shortcut
            if need_s:
                sc, ccs = ca.conv_forward(h, P[f'{name}_ws'], self.zeros(co), st, 0)
            else:
                sc, ccs = h, None

            y = ca.add_inplace(n2, sc)          # 就地加残差
            out = ca.relu_(y)                   # 就地激活

            blocks.append(dict(name=name, cstem=None, cc1=cc1, b1=b1, r1=r1,
                               cc2=cc2, b2=b2, ccs=ccs, out=out, need_s=need_s,
                               h_in=h))
            h = out

        # ---- GAP → FC ----
        gap, gs = ca.gap_forward(h)
        d_a1 = ca.matmul(gap, P['fc_w'], (B, self.n_class), "nn")
        ca.add_bias_(d_a1, P['fc_b'], rows=B, cols=self.n_class)
        d_prob = ca.softmax_(d_a1)
        ca.sync()

        prob = ca.to_host(d_prob, (B, self.n_class))
        cache = dict(stem=(cstem, bnc), blocks=blocks, gs=gs,
                     gap=gap, d_prob=d_prob, B=B)
        return prob, cache

    # ------------------------------------------------------------------
    def backward_and_step(self, cache, yb_onehot_np, apply=True, return_grads=False):
        """算梯度并（可选）做 Adam 更新。
        apply=False, return_grads=True 时只返回梯度字典，供对拍测试用。"""
        B = cache['B']
        NC = self.n_class
        P = self.p
        grads = {}

        d_yh = ca.to_dev(yb_onehot_np)
        d_dz = cache['d_prob']
        ca.sub_scale_(d_dz, d_yh, 1.0 / B)

        g_fcw = ca.matmul(cache['gap'], d_dz, P['fc_w'].shape, "tn")
        g_fcb = ca.colsum(d_dz)
        d_gap = ca.matmul(d_dz, P['fc_w'], (B, P['fc_w'].shape[0]), "nt")

        # GAP 反向需要输出形状，用最后一个块的 out 的形状
        N, Hh, Ww, Cc = cache['blocks'][-1]['out'].shape
        dh = ca.gap_backward(d_gap, (N, Hh, Ww, Cc))

        # ---- 逐块反传（倒序）----
        for bc in reversed(cache['blocks']):
            name = bc['name']
            # 残差之后的 ReLU
            ca.relu_backward_(dh, bc['out'])
            # BN2 反向
            d2, g_g2, g_be2 = ca.bn_backward(dh, self._bn_state(name, '2'), bc['b2'])
            # conv2 反向
            dr1, g_w2, _ = ca.conv_backward(d2, bc['cc2'])
            # ReLU
            ca.relu_backward_(dr1, bc['r1'])
            # BN1 反向
            d1, g_g1, g_be1 = ca.bn_backward(dr1, self._bn_state(name, '1'), bc['b1'])
            # conv1 反向
            dh_new, g_w1, _ = ca.conv_backward(d1, bc['cc1'])
            # shortcut 分支
            if bc['need_s']:
                dsc, g_ws, _ = ca.conv_backward(dh, bc['ccs'])
                ca.add_inplace(dh_new, dsc)
                grads[f'{name}_ws'] = g_ws
            else:
                ca.add_inplace(dh_new, dh)
            grads[f'{name}_w1'] = g_w1
            grads[f'{name}_w2'] = g_w2
            grads[f'{name}_g1'] = g_g1
            grads[f'{name}_be1'] = g_be1
            grads[f'{name}_g2'] = g_g2
            grads[f'{name}_be2'] = g_be2
            dh = dh_new

        # ---- stem 反向 ----
        stem_cstem, stem_bnc = cache['stem']
        # 需要 stem 的 ReLU 输出做掩码。这里用 blocks[0] 的输入 h_in
        h_stem = cache['blocks'][0]['h_in']
        ca.relu_backward_(dh, h_stem)
        dn, g_sg, g_sbe = ca.bn_backward(dh, self._bn_state('stem'), stem_bnc)
        _, g_sw, _ = ca.conv_backward(dn, stem_cstem)

        grads['stem_w'] = g_sw
        grads['stem_g'] = g_sg
        grads['stem_be'] = g_sbe
        grads['fc_w'] = g_fcw
        grads['fc_b'] = g_fcb

        # ---- Adam ----
        if apply:
            self.apply_adam(grads)
        if return_grads:
            return grads
        return None

    def apply_adam(self, grads):
        """对所有梯度做一次 Adam 更新（含解耦权重衰减）"""
        self.step += 1
        bc1 = 1.0 - 0.9 ** self.step
        bc2 = 1.0 - 0.999 ** self.step
        for name, dg in grads.items():
            ca.adam_(self.p[name], dg, self.m[name], self.v[name],
                     self.lr, bc1, bc2, self.wd)
        ca.sync()

    # ------------------------------------------------------------------
    def pull(self):
        """把权重和 BN 统计量拉回主机（存 npz 用）"""
        out = {}
        for k, d in self.p.items():
            out[k] = ca.to_host(d)
        for k, d in self.stats.items():
            out[k] = ca.to_host(d)
        out['n_conv'] = np.array(14)
        out['base'] = np.array(self.base)
        return out

    def num_params(self):
        return sum(d.size for d in self.p.values())
