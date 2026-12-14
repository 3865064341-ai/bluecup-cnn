import os
import sys
import time
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cuda_accel as ca

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

F32 = np.float32

# ============================================================================
#  一、可调参数
# ============================================================================
_HERE = os.path.dirname(os.path.abspath(__file__))

_ap = argparse.ArgumentParser()
_ap.add_argument("--size", type=int, default=128)
_ap.add_argument("--epochs", type=int, default=60)
_ap.add_argument("--lr", type=float, default=0.001)
_ap.add_argument("--batch", type=int, default=64)
_ap.add_argument("--base", type=int, default=16, help="stem 之后的基础通道数")
_ap.add_argument("--wd", type=float, default=1e-4, help="权重衰减")
_ap.add_argument("--patience", type=int, default=999)
_ap.add_argument("--demo-per-class", type=int, default=0,
                 help="每类只用 N 张图（0 = 全部）")
_ap.add_argument("--train-dir", default=os.path.join(_HERE, "butterfly", "train"))
_ap.add_argument("--out-dir", default=_HERE)
_args, _ = _ap.parse_known_args()

SIZE      = _args.size
EPOCHS    = _args.epochs
LR        = _args.lr
BATCH     = _args.batch
BASE      = _args.base
WD        = _args.wd
PATIENCE  = _args.patience
TRAIN_DIR = _args.train_dir
OUT_DIR   = _args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)

os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
MODEL_OUT = os.path.join(OUT_DIR, "models", "resnet14_s%d.npz" % SIZE)
CURVE_OUT = os.path.join(OUT_DIR, "resnet14_curves_s%d.png" % SIZE)


# ============================================================================
#  二、残差块怎么排布
# ============================================================================
def layer_plan(base):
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


def he_init(shape):
    KH, KW, C, F = shape
    return (np.random.randn(*shape) * np.sqrt(2.0 / (KH * KW * C))).astype(F32)


# ============================================================================
#  三、网络：参数在显存里，前向反向都在显存里算
# ============================================================================
class ResNet14:
    def __init__(self, n_class, base=16, lr=0.001, wd=0.0):
        ca.init()
        self.base = base
        self.n_class = n_class
        self.lr = lr
        self.wd = wd
        self.step = 0
        self.plan = layer_plan(base)

        self.p = {}
        self.stats = {}
        self.m = {}
        self.v = {}
        self._zero = {}

        C_out = base * 4
        self._add('stem_w', he_init((3, 3, 3, base)))
        self._add_bn('stem', base)

        for name, ci, co, st, need_s in self.plan:
            self._add(f'{name}_w1', he_init((3, 3, ci, co)))
            self._add_bn(name, co, '1')
            self._add(f'{name}_w2', he_init((3, 3, co, co)))
            self._add_bn(name, co, '2')
            if need_s:
                self._add(f'{name}_ws', he_init((1, 1, ci, co)))

        self._add('fc_w', (np.random.randn(C_out, n_class) *
                           np.sqrt(2.0 / C_out)).astype(F32))
        self._add('fc_b', np.zeros((1, n_class), F32))

    def _add(self, name, host_arr):
        self.p[name] = ca.to_dev(host_arr)
        self.m[name] = ca.zeros_dev(host_arr.shape)
        self.v[name] = ca.zeros_dev(host_arr.shape)

    def _add_bn(self, name, C, idx=''):
        for k, init in [(f'{name}_g{idx}', np.ones(C, F32)),
                        (f'{name}_be{idx}', np.zeros(C, F32))]:
            self.p[k] = ca.to_dev(init)
            self.m[k] = ca.zeros_dev((C,))
            self.v[k] = ca.zeros_dev((C,))
        self.stats[f'{name}_rm{idx}'] = ca.zeros_dev((C,))
        self.stats[f'{name}_rv{idx}'] = ca.to_dev(np.ones(C, F32))

    def zeros(self, n):
        d = self._zero.get(n)
        if d is None:
            d = ca.to_dev(np.zeros(n, F32))
            self._zero[n] = d
        return d

    def _bn(self, name, idx=''):
        return ca.BnState(self.p[f'{name}_g{idx}'], self.p[f'{name}_be{idx}'],
                          self.stats[f'{name}_rm{idx}'], self.stats[f'{name}_rv{idx}'])

    def forward(self, xb_np, training=True):
        B = len(xb_np)
        d_x = ca.to_dev(xb_np)
        P = self.p

        c, cstem = ca.conv_forward(d_x, P['stem_w'], self.zeros(self.base), 2, 1)
        n, bnc = ca.bn_forward(c, self._bn('stem'), training)
        h = ca.relu_(n)

        blocks = []
        for name, ci, co, st, need_s in self.plan:
            c1, cc1 = ca.conv_forward(h, P[f'{name}_w1'], self.zeros(co), st, 1)
            n1, b1 = ca.bn_forward(c1, self._bn(name, '1'), training)
            r1 = ca.relu_(n1)

            c2, cc2 = ca.conv_forward(r1, P[f'{name}_w2'], self.zeros(co), 1, 1)
            n2, b2 = ca.bn_forward(c2, self._bn(name, '2'), training)

            if need_s:
                sc, ccs = ca.conv_forward(h, P[f'{name}_ws'], self.zeros(co), st, 0)
            else:
                sc, ccs = h, None

            y = ca.add_inplace(n2, sc)
            out = ca.relu_(y)

            blocks.append(dict(name=name, cc1=cc1, b1=b1, r1=r1, cc2=cc2, b2=b2,
                               ccs=ccs, out=out, need_s=need_s, h_in=h))
            h = out

        gap, gs = ca.gap_forward(h)
        d_a1 = ca.matmul(gap, P['fc_w'], (B, self.n_class), "nn")
        ca.add_bias_(d_a1, P['fc_b'], rows=B, cols=self.n_class)
        d_prob = ca.softmax_(d_a1)
        ca.sync()

        prob = ca.to_host(d_prob, (B, self.n_class))
        return prob, dict(blocks=blocks, gs=gs, gap=gap,
                          d_prob=d_prob, stem=(cstem, bnc), B=B)

    def backward_and_step(self, cache, y_onehot_np):
        B = cache['B']
        P = self.p
        grads = {}

        ca.sub_scale_(cache['d_prob'], ca.to_dev(y_onehot_np), 1.0 / B)
        grads['fc_w'] = ca.matmul(cache['gap'], cache['d_prob'], P['fc_w'].shape, "tn")
        grads['fc_b'] = ca.colsum(cache['d_prob'])
        d_gap = ca.matmul(cache['d_prob'], P['fc_w'], (B, P['fc_w'].shape[0]), "nt")

        N, H, W, C = cache['blocks'][-1]['out'].shape
        dh = ca.gap_backward(d_gap, (N, H, W, C))

        for bc in reversed(cache['blocks']):
            name = bc['name']
            ca.relu_backward_(dh, bc['out'])
            d2, g_g2, g_be2 = ca.bn_backward(dh, self._bn(name, '2'), bc['b2'])
            dr1, g_w2, _ = ca.conv_backward(d2, bc['cc2'])
            ca.relu_backward_(dr1, bc['r1'])
            d1, g_g1, g_be1 = ca.bn_backward(dr1, self._bn(name, '1'), bc['b1'])
            dh_new, g_w1, _ = ca.conv_backward(d1, bc['cc1'])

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

        stem_cstem, stem_bnc = cache['stem']
        ca.relu_backward_(dh, cache['blocks'][0]['h_in'])
        dn, g_sg, g_sbe = ca.bn_backward(dh, self._bn('stem'), stem_bnc)
        _, g_sw, _ = ca.conv_backward(dn, stem_cstem)
        grads['stem_w'] = g_sw
        grads['stem_g'] = g_sg
        grads['stem_be'] = g_sbe

        self.step += 1
        bc1 = 1.0 - 0.9 ** self.step
        bc2 = 1.0 - 0.999 ** self.step
        for k, dg in grads.items():
            ca.adam_(P[k], dg, self.m[k], self.v[k], self.lr, bc1, bc2, self.wd)
        ca.sync()
        return grads

    def pull(self):
        out = {k: ca.to_host(d) for k, d in self.p.items()}
        out.update({k: ca.to_host(d) for k, d in self.stats.items()})
        out['n_conv'] = np.array(14)
        out['base'] = np.array(self.base)
        return out

    def num_params(self):
        return sum(d.size for d in self.p.values())


# ============================================================================
#  四、读图与划分
# ============================================================================
def load_data():
    classes = sorted(d for d in os.listdir(TRAIN_DIR)
                     if os.path.isdir(os.path.join(TRAIN_DIR, d)))
    X, y = [], []
    t0 = time.time()
    for idx, name in enumerate(classes):
        folder = os.path.join(TRAIN_DIR, name)
        files = os.listdir(folder)
        if _args.demo_per_class > 0:
            files = files[:_args.demo_per_class]
        for fn in files:
            with Image.open(os.path.join(folder, fn)) as im:
                X.append(np.asarray(im.convert("RGB").resize((SIZE, SIZE)),
                                    dtype=F32) / 255.0)
            y.append(idx)
    X, y = np.array(X), np.array(y)
    print(f"全部数据: {X.shape}   读图耗时 {time.time()-t0:.1f} 秒")

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_val = max(int(len(X) * 0.2), 1)
    X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]
    X_tr, y_tr = X[idx[n_val:]], y[idx[n_val:]]
    del X, y

    X_tr = np.concatenate([X_tr, X_tr[:, :, ::-1, :]], axis=0)
    y_tr = np.concatenate([y_tr, y_tr], axis=0)
    print(f"训练集: {len(y_tr)}   验证集: {len(y_val)}")
    return X_tr, y_tr, X_val, y_val, classes


# ============================================================================
#  五、训练
# ============================================================================
def main():
    X_tr, y_tr, X_val, y_val, classes = load_data()
    n_class = len(classes)

    net = ResNet14(n_class=n_class, base=BASE, lr=LR, wd=WD)
    print(f"参数量: {net.num_params():,}")
    print(f"配置: lr={LR}  batch={BATCH}  epochs={EPOCHS}  权重衰减={WD}")
    print()

    hist = dict(tr_loss=[], tr_acc=[], va_loss=[], va_acc=[], sec=[])
    best_acc, best_state = -1.0, None
    best_loss, no_improve = float("inf"), 0
    rng = np.random.RandomState(0)
    T0 = time.time()

    mile1 = int(EPOCHS * 0.6)
    mile2 = int(EPOCHS * 0.85)

    for epoch in range(EPOCHS):
        te = time.time()
        if epoch in (mile1, mile2):
            net.lr *= 0.2
            print(f"  >>> 第{epoch+1}轮：学习率降到 {net.lr:.6f}")

        perm = rng.permutation(len(y_tr))
        tot_loss, ok, total = 0.0, 0, 0

        for s in range(0, len(y_tr), BATCH):
            bi = perm[s:s + BATCH]
            xb, yb = X_tr[bi], y_tr[bi]
            B = len(yb)

            prob, cache = net.forward(xb, training=True)
            y_onehot = np.eye(n_class, dtype=F32)[yb]
            loss = float(-np.sum(y_onehot * np.log(prob + 1e-7)) / B)
            net.backward_and_step(cache, y_onehot)

            tot_loss += loss * B
            ok += int((prob.argmax(axis=1) == yb).sum())
            total += B

        tr_loss, tr_acc = tot_loss / total, ok / total

        v_loss, v_ok = 0.0, 0
        for s in range(0, len(y_val), 128):
            xb, yb = X_val[s:s + 128], y_val[s:s + 128]
            prob, _ = net.forward(xb, training=False)
            y_onehot = np.eye(n_class, dtype=F32)[yb]
            v_loss += float(-np.sum(y_onehot * np.log(prob + 1e-7)))
            v_ok += int((prob.argmax(axis=1) == yb).sum())
        va_loss, va_acc = v_loss / len(y_val), v_ok / len(y_val)

        sec = time.time() - te
        for k, v in [('tr_loss', tr_loss), ('tr_acc', tr_acc),
                     ('va_loss', va_loss), ('va_acc', va_acc), ('sec', sec)]:
            hist[k].append(v)

        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = net.pull()
            mark = "  <- 新最好"

        print(f"epoch {epoch+1:3d}/{EPOCHS}  train_loss={tr_loss:.4f}  "
              f"train_acc={tr_acc:.4f}  val_loss={va_loss:.4f}  "
              f"val_acc={va_acc:.4f}  耗时={sec:.1f}s{mark}")

        if va_loss < best_loss * 0.995:
            best_loss, no_improve = va_loss, 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n>>> 早停：连续 {PATIENCE} 轮 val_loss 没实质下降")
                break

    el = time.time() - T0
    n_ep = len(hist['sec'])
    print()
    print(f"最佳 val_acc = {best_acc:.4f}")
    print(f"训练总耗时 = {el:.1f} 秒（{n_ep} 轮，平均 {el/n_ep:.1f} 秒/轮）")

    if best_state is not None:
        np.savez(MODEL_OUT, **best_state)
        print(f"模型已保存: {MODEL_OUT}")

    xs = range(1, n_ep + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xs, hist['tr_loss'], label='train')
    ax[0].plot(xs, hist['va_loss'], label='val')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss')
    ax[0].set_title('ResNet-14 loss'); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(xs, hist['tr_acc'], label='train')
    ax[1].plot(xs, hist['va_acc'], label='val')
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('accuracy')
    ax[1].set_title('ResNet-14 accuracy'); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(CURVE_OUT, dpi=140)
    print(f"曲线已保存: {CURVE_OUT}")


if __name__ == "__main__":
    main()
