#!/usr/bin/env python3
"""Synthetic classification with ReLU ICNNs, inference by the bundle entropy method.

TensorFlow 2 (tf.compat.v1 graph mode) version of synthetic-cls/icnn.py with
the same FICNN / PICNN architectures and datasets. Instead of 30 steps of
gradient descent on y, the prediction for x is

    y*(x) = argmin_{y in [0,1]}  E(x, y) - H(y),
    H(y) = -y log y - (1-y) log(1-y),

found with lib/bundle_entropy.solveBatch (10 iterations, start y = 0.5): it
builds cutting planes of E from its gradients and solves each entropy-
regularized subproblem with an interior-point method. With one label the
cutting planes become linearly dependent after one cut, so it runs with
rank_stop=False (see lib/bundle_entropy.py).

Training follows multi-label-cls/icnn_ebundle.py: the loss is the binary cross
entropy of y*, differentiated through the final bundle subproblem's
optimality conditions (crossEntrGrad), which gives the surrogate
F = c * E(x, y_i) + dE/dy(x, y_i) . v summed over the active cuts y_i.
"""
import argparse, csv, json, os, shutil, sys, time

import numpy as np
import numpy.random as npr
import tensorflow as tf

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import cm
import matplotlib.pyplot as plt
plt.style.use('bmh')

from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.metrics import f1_score

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import bundle_entropy

tf1 = tf.compat.v1
tf1.disable_eager_execution()
DT = tf.float64


def fc(x, n, scope, reuse, bias=True, activation=None):
    """tflearn.fully_connected equivalent: truncated normal (0.02), zero bias."""
    nIn = x.get_shape()[1]
    with tf1.variable_scope(scope, reuse=reuse):
        W = tf1.get_variable('W', [nIn, n], dtype=DT,
                             initializer=tf1.truncated_normal_initializer(stddev=0.02))
        out = tf.matmul(x, W)
        if bias:
            out = out + tf1.get_variable('b', [n], dtype=DT, initializer=tf1.zeros_initializer())
    return activation(out) if activation is not None else out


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
    return X.astype(np.float64), Y.reshape((-1, 1)).astype(np.float64)


class Model:
    def __init__(self, nFeatures, sess, model, nIter):
        self.sess, self.nIter = sess, nIter
        self.x_ = tf1.placeholder(DT, [None, nFeatures], name='x')
        self.y_ = tf1.placeholder(DT, [None, 1], name='y')
        self.v_ = tf1.placeholder(DT, [None, 1], name='v')
        self.c_ = tf1.placeholder(DT, [None], name='c')

        f = self.f_picnn if model == 'picnn' else self.f_ficnn
        self.E_ = f(self.x_, self.y_)
        self.dE_dy_ = tf1.gradients(tf.reduce_sum(self.E_), self.y_)[0]
        self.F_ = self.c_*self.E_ + tf.reduce_sum(self.dE_dy_*self.v_, 1)

        self.theta_ = tf1.trainable_variables()
        self.opt = tf1.train.AdamOptimizer(0.001)
        self.gv_ = [(g, v) for g, v in self.opt.compute_gradients(tf.reduce_sum(self.F_), self.theta_)
                    if g is not None]
        self.train_step = self.opt.apply_gradients(self.gv_)
        self.theta_cvx_ = [v for v in self.theta_ if 'proj' in v.name and 'W:' in v.name]
        self.makeCvx = [v.assign(tf.abs(v)/10.) for v in self.theta_cvx_]
        self.proj = [v.assign(tf.maximum(v, 0)) for v in self.theta_cvx_]

    # --- architectures: same as synthetic-cls/icnn.py ------------------------
    def f_ficnn(self, x, y, reuse=False):
        xy = tf.concat((x, y), 1)
        prevZ = None
        for i, sz in enumerate([200, 200, 1]):
            z_add = [fc(xy, sz, 'z_x{}'.format(i), reuse)]
            if prevZ is not None:
                z_add.append(fc(prevZ, sz, 'z_z{}_proj'.format(i), reuse, bias=False))
            if sz != 1:
                z = tf.nn.relu(tf.add_n(z_add))
            prevZ = z
        # As in the original, the sz == 1 layer is built but unused: the
        # energy is the sum of the last hidden layer.
        return tf.reduce_sum(z, 1)

    def f_picnn(self, x, y, reuse=False):
        prevZ, prevU = None, x
        for layerI, sz in enumerate([200, 200, 1]):
            if sz != 1:
                u = tf.nn.relu(fc(prevU, sz, 'u'+str(layerI), reuse))
            z_add = []
            if prevZ is not None:
                zu_u = fc(prevU, prevU.get_shape()[1], 'z{}_zu_u'.format(layerI), reuse,
                          activation=tf.nn.relu)
                z_add.append(fc(prevZ*zu_u, sz, 'z{}_zu_proj'.format(layerI), reuse, bias=False))
            yu_u = fc(prevU, 1, 'z{}_yu_u'.format(layerI), reuse)
            z_add.append(fc(y*yu_u, sz, 'z{}_yu'.format(layerI), reuse, bias=False))
            z_add.append(fc(prevU, sz, 'z{}_u'.format(layerI), reuse))
            z = tf.add_n(z_add)
            if sz != 1:
                z = tf.nn.relu(z)
            prevU, prevZ = u, z
        return tf.reshape(z, [-1])

    # --- inference ---------------------------------------------------------------
    def infer(self, X):
        def fg(yhats):
            E, g = self.sess.run([self.E_, self.dE_dy_], {self.x_: X, self.y_: yhats})
            return E, g
        y0 = np.full((X.shape[0], 1), 0.5)
        return bundle_entropy.solveBatch(fg, y0, nIter=self.nIter, rank_stop=False)

    def predict(self, X):
        return self.infer(X)[0].ravel()

    # --- training (as multi-label-cls/icnn_ebundle.py) ------------------------------
    def train_feed(self, X, Y):
        yN, G, h, lam, ys, nIters = self.infer(X)
        xs, yv, vs, cs = [], [], [], []
        for j in range(len(X)):
            Gj, hj, lj, yj = active_cuts(yN[j], G[j], h[j], lam[j], ys[j])
            cy, clam, _ = crossEntrGrad(yN[j], Y[j], Gj)
            for i in range(len(Gj)):
                xs.append(X[j]); yv.append(yj[i])
                vs.append(lj[i]*cy + clam[i]*(yN[j] - yj[i]))
                cs.append(clam[i])
        fd = {self.x_: np.array(xs), self.y_: np.array(yv),
              self.v_: np.array(vs), self.c_: np.array(cs)}
        return fd, yN.ravel(), float(np.mean([len(g) for g in G]))

    def train(self, args, save, X, Y):
        self.sess.run(tf1.global_variables_initializer())
        self.sess.run(self.makeCvx)
        f = open(os.path.join(save, 'train.csv'), 'w')
        w = csv.writer(f)
        w.writerow(['iter', 'loss', 'cross_entropy', 'acc', 'active_cuts'])
        best, t0 = None, time.time()
        for i in range(args.nEpoch):
            fd, yn, nCuts = self.train_feed(X, Y)
            mse = float(np.mean((yn - Y.ravel())**2))
            acc = float(np.mean((yn > 0.5) == (Y.ravel() > 0.5)))
            self.sess.run(self.train_step, fd)
            self.sess.run(self.proj)
            w.writerow((i, mse, crossEntr(Y.ravel(), yn)/len(yn), acc, nCuts))
            if best is None or mse < best['mse']:
                best = {'epoch': i, 'mse': mse, 'acc': acc}
                self.plot(os.path.join(save, 'best.png'), X, Y)
        f.close()
        yn = self.predict(X)
        np.save(os.path.join(save, 'final_pred.npy'), yn)
        self.plot(os.path.join(save, 'final.png'), X, Y)
        yt, yp = (Y.ravel() > 0.5).astype(int), (yn > 0.5).astype(int)
        return {'best': best, 'final_mse': float(np.mean((yn - Y.ravel())**2)),
                'final_acc': float(np.mean(yt == yp)),
                'final_macro_f1': float(f1_score(yt, yp, average='macro')),
                'solver_failures': bundle_entropy.FAILURES[0],
                'seconds': round(time.time() - t0, 1)}

    def plot(self, loc, X, Y):
        x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
        y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 20), np.linspace(y_min, y_max, 20))
        yn = self.predict(np.vstack((xx.ravel(), yy.ravel())).T)
        zz = 1. - np.clip(yn, 0., 1.).reshape(xx.shape)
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


def active_cuts(y, G, h, lam, ys, tol=1e-7, slope_tol=1e-5):
    """The cuts crossEntrGrad should treat as tight at the solution y.

    Keeps cuts whose value is within tol of the bundle model's max (the
    interior-point solver can leave dual weights of ~1e-7 on cuts that are not
    tight). Of tight cuts whose slopes differ by less than
    slope_tol * (1 + |slope|), keeps only the one with the largest weight: such
    near-parallel pairs come from units with near-zero weights, and treating
    them as a kink makes crossEntrGrad's system nearly singular and its
    gradient blow up."""
    G = np.array(G); h = np.array(h); lam = np.array(lam)
    vals = G.dot(y) + h
    idx = np.where(vals >= vals.max() - tol*(1. + abs(vals.max())))[0]
    kept = []
    for i in idx[np.argsort(-lam[idx])]:
        if all(np.linalg.norm(G[i] - G[j]) > slope_tol*(1. + np.linalg.norm(G[j]))
               for j in kept):
            kept.append(i)
    kept = np.array(sorted(kept))
    l = lam[kept]
    l = l/l.sum() if l.sum() > 0 else np.full(len(kept), 1./len(kept))
    return G[kept], h[kept], l, [ys[i] for i in kept]


def crossEntrGrad(y, trueY, G):
    """As in multi-label-cls/icnn_ebundle.py; lstsq if the KKT matrix is singular."""
    k, n = G.shape
    y_ = np.clip(np.copy(y), 1e-8, 1.-1e-8)
    z = 1./y_ + 1./(1.-y_)
    zinv = 1./z
    G_zinv = G*zinv
    H = np.block([[np.dot(G_zinv, G.T), np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    dl = trueY/y_ - (1-trueY)/(1-y_)
    b = np.concatenate([np.dot(G_zinv, dl), np.zeros(1)])
    try:
        sol = np.linalg.solve(H, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(H, b, rcond=None)[0]
    clam, ct = np.split(sol, [k])
    cy = zinv*dl - np.dot((G*zinv).T, clam)
    cy[(y == 0) | (y == 1)] = 0
    return cy, clam, ct


def crossEntr(trueY, y):
    y = np.clip(y, 1e-12, 1-1e-12)
    return float(-np.sum(trueY*np.log(y) + (1.-trueY)*np.log(1.-y)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default='work-ebundle')
    p.add_argument('--nEpoch', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', default='picnn', choices=['picnn', 'ficnn'])
    p.add_argument('--dataset', default='moons', choices=['moons', 'circles', 'linear'])
    p.add_argument('--inference_nIter', type=int, default=10)
    args = p.parse_args()

    npr.seed(args.seed)
    tf1.set_random_seed(args.seed)
    save = os.path.join(args.save, '{}.{}'.format(args.model, args.dataset))
    shutil.rmtree(save, ignore_errors=True)
    os.makedirs(save)
    X, Y = make_data(args.dataset)
    cfg = tf1.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)
    with tf1.Session(config=cfg) as sess:
        m = Model(X.shape[1], sess, args.model, args.inference_nIter)
        res = m.train(args, save, X, Y)
    res.update(vars(args))
    with open(os.path.join(save, 'result.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
