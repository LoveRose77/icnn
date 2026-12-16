#!/usr/bin/env python3
"""Port of synthetic-cls/icnn.py (TensorFlow 0.10 + tflearn) to TensorFlow 2.x, ReLU.

Runs in TF1 graph mode via tf.compat.v1 so the model, the unrolled 30-step
momentum gradient descent over y, the convexity projection and the training
loop are the same as in the original. tflearn.fully_connected is replaced by
an equivalent fc() (truncated-normal init, stddev 0.02, zero bias). Also
records training-set accuracy and a numerical convexity check of the energy.
This is the gradient-descent baseline for icnn_qp.py.
"""
import argparse, csv, json, os, shutil, time

import numpy as np
import numpy.random as npr
import tensorflow as tf

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import cm
import matplotlib.pyplot as plt
plt.style.use('bmh')

from sklearn.datasets import make_moons, make_circles, make_classification

tf1 = tf.compat.v1
tf1.disable_eager_execution()

ACT_Z = ACT_U = tf.nn.relu


def fc(x, n, scope, reuse, bias=True, activation=None):
    nIn = x.get_shape()[1]
    with tf1.variable_scope(scope, reuse=reuse):
        W = tf1.get_variable('W', [nIn, n],
                             initializer=tf1.truncated_normal_initializer(stddev=0.02))
        out = tf.matmul(x, W)
        if bias:
            b = tf1.get_variable('b', [n], initializer=tf1.zeros_initializer())
            out = out + b
    if activation is not None:
        out = activation(out)
    return out


def make_data(name):
    if name == "moons":
        X, Y = make_moons(noise=0.3, random_state=0)
    elif name == "circles":
        X, Y = make_circles(noise=0.2, factor=0.5, random_state=0)
        Y = 1. - Y
    elif name == "linear":
        X, Y = make_classification(n_features=2, n_redundant=0, n_informative=2,
                                   random_state=1, n_clusters_per_class=1)
        rng = np.random.RandomState(2)
        X += 2 * rng.uniform(size=X.shape)
    return X, Y.reshape((-1, 1)).astype(np.float32)


class Model:
    def __init__(self, nFeatures, nLabels, sess, model, nGdIter):
        self.nLabels = nLabels
        self.sess = sess
        self.trueY_ = tf1.placeholder(tf.float32, [None, nLabels], name='trueY')
        self.x_ = tf1.placeholder(tf.float32, [None, nFeatures], name='x')
        self.y0_ = tf1.placeholder(tf.float32, [None, nLabels], name='y')

        f = self.f_picnn if model == 'picnn' else self.f_ficnn
        E0_ = f(self.x_, self.y0_)
        self.E_ = tf.reduce_sum(E0_, axis=1)  # tf.gradients sums the outputs too

        lr, momentum = 0.01, 0.9
        yi_, Ei_, vi_ = self.y0_, E0_, 0
        for i in range(nGdIter):
            prev_vi_ = vi_
            vi_ = momentum*prev_vi_ - lr*tf1.gradients(Ei_, yi_)[0]
            yi_ = yi_ - momentum*prev_vi_ + (1.+momentum)*vi_
            Ei_ = f(self.x_, yi_, True)
        self.yn_ = yi_

        self.mse_ = tf.reduce_mean(tf.square(self.yn_ - self.trueY_))
        self.opt = tf1.train.AdamOptimizer(0.001)
        self.theta_ = tf1.trainable_variables()
        self.gv_ = [(g, v) for g, v in self.opt.compute_gradients(self.mse_, self.theta_)
                    if g is not None]
        self.train_step = self.opt.apply_gradients(self.gv_)

        self.theta_cvx_ = [v for v in self.theta_ if 'proj' in v.name and 'W:' in v.name]
        self.makeCvx = [v.assign(tf.abs(v)/10.) for v in self.theta_cvx_]
        self.proj = [v.assign(tf.maximum(v, 0)) for v in self.theta_cvx_]

    # --- architectures: same as the original file -------------------------
    def f_ficnn(self, x, y, reuse=False):
        xy = tf.concat((x, y), 1)
        prevZ = None
        for i, sz in enumerate([200, 200, 1]):
            z_add = [fc(xy, sz, 'z_x{}'.format(i), reuse, bias=True)]
            if prevZ is not None:
                z_add.append(fc(prevZ, sz, 'z_z{}_proj'.format(i), reuse, bias=False))
            # Kept as in the original: on the last layer (sz == 1) z is not
            # reassigned, so the energy is the sum of the 200 layer-2 units.
            if sz != 1:
                z = ACT_Z(tf.add_n(z_add))
            prevZ = z
        return tf.reshape(z, [-1, int(np.prod(z.get_shape()[1:]))])

    def f_picnn(self, x, y, reuse=False):
        prevZ, prevU = None, x
        for layerI, sz in enumerate([200, 200, 1]):
            if sz != 1:
                u = ACT_U(fc(prevU, sz, 'u'+str(layerI), reuse))
            z_add = []
            if prevZ is not None:
                prevU_sz = prevU.get_shape()[1]
                zu_u = fc(prevU, prevU_sz, 'z{}_zu_u'.format(layerI), reuse,
                          bias=True, activation=ACT_U)
                z_add.append(fc(prevZ * zu_u, sz, 'z{}_zu_proj'.format(layerI), reuse,
                                bias=False))
            yu_u = fc(prevU, self.nLabels, 'z{}_yu_u'.format(layerI), reuse, bias=True)
            z_add.append(fc(y * yu_u, sz, 'z{}_yu'.format(layerI), reuse, bias=False))
            z_add.append(fc(prevU, sz, 'z{}_u'.format(layerI), reuse, bias=True))
            z = tf.add_n(z_add)
            if sz != 1:
                z = ACT_Z(z)
            prevU, prevZ = u, z
        return tf.reshape(z, [-1, int(np.prod(z.get_shape()[1:]))])

    # --- training -----------------------------------------------------------
    def predict(self, X):
        y0 = np.full((X.shape[0], 1), 0.5)
        return self.sess.run(self.yn_, {self.x_: X, self.y0_: y0})

    def train(self, args, save, X, Y):
        self.sess.run(tf1.global_variables_initializer())
        self.sess.run(self.makeCvx)
        trainF = open(os.path.join(save, 'train.csv'), 'w')
        w = csv.writer(trainF)
        w.writerow(['iter', 'loss', 'acc'])
        best = None
        t0 = time.time()
        for i in range(args.nEpoch):
            y0 = np.full(Y.shape, 0.5)
            _, mse, yn = self.sess.run([self.train_step, self.mse_, self.yn_],
                                       {self.x_: X, self.y0_: y0, self.trueY_: Y})
            if self.proj:
                self.sess.run(self.proj)
            acc = float(np.mean((yn > 0.5) == (Y > 0.5))) if np.all(np.isfinite(yn)) else float('nan')
            w.writerow((i, mse, acc))
            if np.isfinite(mse) and (best is None or mse < best['mse']):
                best = {'epoch': i, 'mse': float(mse), 'acc': acc}
                self.plot(os.path.join(save, 'best.png'), X, Y)
        trainF.close()
        yn = self.predict(X)
        np.save(os.path.join(save, 'final_pred.npy'), yn)
        final_acc = float(np.mean((yn > 0.5) == (Y > 0.5))) if np.all(np.isfinite(yn)) else float('nan')
        self.plot(os.path.join(save, 'final.png'), X, Y)
        cvx = self.check_convexity(X, args.model)
        return {'convexity': cvx, 'best': best, 'final_mse': float(mse), 'final_acc': final_acc,
                'seconds': round(time.time() - t0, 1)}

    def energy(self, X, Yv):
        return self.sess.run(self.E_, {self.x_: X, self.y0_: Yv.reshape(-1, 1)}).astype(np.float64)

    def check_convexity(self, X, model):
        """Second differences of the energy along lines; negative = non-convex."""
        def frac_bad(E):  # E: [nLines, nPts], computed in float32
            d2 = E[:, 2:] - 2*E[:, 1:-1] + E[:, :-2]
            scale = np.maximum(1.0, np.ptp(E, axis=1, keepdims=True))
            # float32 rounding: each E value is off by up to ~eps*|E|, so a
            # second difference can be off by ~4*eps*|E| on a flat stretch.
            noise = 4 * np.finfo(np.float32).eps * np.max(np.abs(E), axis=1, keepdims=True)
            tol = np.maximum(1e-4 * scale, 10 * noise)
            return float(np.mean(np.any(d2 < -tol, axis=1))), float(np.min(d2 / scale))
        x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
        y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 20), np.linspace(y_min, y_max, 20))
        G = np.vstack((xx.ravel(), yy.ravel())).T
        ys = np.linspace(-0.5, 1.5, 81)
        E = self.energy(np.repeat(G, len(ys), 0), np.tile(ys, len(G))).reshape(len(G), len(ys))
        out = {}
        out['y_frac_nonconvex'], out['y_worst_rel_d2'] = frac_bad(E)
        if model == 'ficnn':  # FICNN should be jointly convex in (x, y)
            rng = np.random.RandomState(0)
            lo, hi = np.array([x_min, y_min, -0.5]), np.array([x_max, y_max, 1.5])
            A, B = lo + (hi-lo)*rng.rand(500, 3), lo + (hi-lo)*rng.rand(500, 3)
            t = np.linspace(0, 1, 41)[None, :, None]
            P = (A[:, None, :]*(1-t) + B[:, None, :]*t).reshape(-1, 3)
            Ej = self.energy(P[:, :2], P[:, 2]).reshape(500, 41)
            out['xy_frac_nonconvex'], out['xy_worst_rel_d2'] = frac_bad(Ej)
        return out

    def plot(self, loc, X, Y):
        x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
        y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 20), np.linspace(y_min, y_max, 20))
        yn = self.predict(np.vstack((xx.ravel(), yy.ravel())).T)
        yn = np.nan_to_num(np.clip(yn, 0., 1.), nan=0.5)
        zz = 1. - yn.reshape(xx.shape)
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        plt.axis([x_min, x_max, y_min, y_max])
        fig.subplots_adjust(bottom=0, top=1, left=0, right=1)
        ax.set_autoscale_on(False); ax.grid(False)
        plt.contourf(xx, yy, zz, np.linspace(0.0, 1.0, 10), alpha=0.5, cmap=cm.bwr)
        f = Y.ravel()
        plt.scatter(X[f == 0, 0], X[f == 0, 1], color='red')
        plt.scatter(X[f == 1, 0], X[f == 1, 1], color='blue')
        plt.savefig(loc, dpi=60)
        plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default='work')
    p.add_argument('--nEpoch', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', default='picnn', choices=['picnn', 'ficnn'])
    p.add_argument('--dataset', default='moons', choices=['moons', 'circles', 'linear'])
    args = p.parse_args()

    npr.seed(args.seed)
    tf1.set_random_seed(args.seed)
    save = os.path.join(args.save, '{}.{}'.format(args.model, args.dataset))
    shutil.rmtree(save, ignore_errors=True)
    os.makedirs(save)

    X, Y = make_data(args.dataset)
    cfg = tf1.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)
    with tf1.Session(config=cfg) as sess:
        m = Model(X.shape[1], 1, sess, args.model, nGdIter=30)
        res = m.train(args, save, X, Y)
    res.update(vars(args))
    with open(os.path.join(save, 'result.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
