#!/usr/bin/env python3
"""Synthetic classification with ICNNs whose predictions solve a quadratic program.

TensorFlow 2 (tf.compat.v1 graph mode) version of synthetic-cls/icnn.py, ReLU
activations, same FICNN / PICNN architectures and datasets. Instead of 30 steps
of gradient descent on y, the prediction for an input x is the y part of the
solution of

    minimize_{y, z_1..z_k}  z_k + lam/2 ||y - yhat||^2 + mu/2 sum_{i=1}^{k-1} ||z_i||^2
    subject to              z_{i+1} >= Wz_i z_i + Wy_i y + b_i,   i = 0..k-1
                            z_i >= 0,                             i = 1..k-1

where x is folded into Wz_i, Wy_i and b_i (see build_qp), Wz_0 = 0, and
yhat = 0.5 (--yhat). The z_k epigraph constraint and z_i >= 0 encode the ReLU
layers; because the z-to-z weights are kept non-negative, every constraint
"z_i >= max(0, .)" is tight at the optimum, so z_i equals the ReLU network's
hidden activations and the QP is equivalent to

    minimize_y  phi(y) = E(x, y) + lam/2 ||y - yhat||^2 + mu/2 sum_i ||h_i(x, y)||^2,

a strongly convex, piecewise-quadratic function of y alone (y is 1-D here).
solve() minimizes phi exactly with a safeguarded Newton / bisection method,
which gives the QP's primal solution (y*, z* = hidden activations); the dual
variables follow from the KKT conditions (qp_duals). --verify N solves the
explicit QP for N inputs with a generic solver (cvxpy) and reports the gap.

Training minimizes the MSE of y* (as the original) by differentiating the QP's
KKT conditions (implicit function theorem, as in OptNet), restricted to the
active constraints:
  * at a smooth optimum, phi'(y*) = 0 with the active set fixed, so
    dy*/dtheta = -(d phi'/d theta) / phi''(y*);
  * at a kink (both constraints of one hidden unit active), y* follows
    a_d(y*, theta) = 0 for that unit's pre-activation a_d, so
    dy*/dtheta = -(d a_d/d theta) / (d a_d/d y).
Both are applied through a surrogate loss whose theta-gradient equals
d MSE / d theta.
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
from sklearn.metrics import f1_score

tf1 = tf.compat.v1
tf1.disable_eager_execution()
DT = tf.float64  # float64 so the QP is solved to ~1e-9, not float32 round-off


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
    def __init__(self, nFeatures, sess, model, lam, mu, yhat):
        self.sess, self.model = sess, model
        self.lam, self.mu, self.yhat = lam, mu, yhat
        self.x_ = tf1.placeholder(DT, [None, nFeatures], name='x')
        self.y_ = tf1.placeholder(DT, [None, 1], name='y')

        f = self.f_picnn if model == 'picnn' else self.f_ficnn
        self.E_, self.a_ = f(self.x_, self.y_)          # energy, hidden pre-activations
        h = [tf.nn.relu(a) for a in self.a_]
        self.phi_ = (self.E_ + 0.5*lam*tf.reduce_sum(tf.square(self.y_ - yhat), 1)
                     + 0.5*mu*tf.add_n([tf.reduce_sum(tf.square(hi), 1) for hi in h]))
        self.g_ = tf1.gradients(tf.reduce_sum(self.phi_), self.y_)[0]   # phi'(y), per example
        self.H_ = tf1.gradients(tf.reduce_sum(self.g_), self.y_)[0]     # phi''(y) on the piece

        # Surrogate for the KKT-based gradient (see module docstring).
        self.cg_ = tf1.placeholder(DT, [None, 1], name='cg')
        self.ca_ = [tf1.placeholder(DT, a.get_shape(), name='ca%d' % i)
                    for i, a in enumerate(self.a_)]
        self.kink_mask_ = [tf1.placeholder(DT, a.get_shape(), name='km%d' % i)
                           for i, a in enumerate(self.a_)]
        ad = tf.add_n([tf.reduce_sum(m*a, 1, keepdims=True)
                       for m, a in zip(self.kink_mask_, self.a_)])
        self.dad_dy_ = tf1.gradients(tf.reduce_sum(ad), self.y_)[0]
        surrogate = -(tf.reduce_sum(self.cg_*self.g_)
                      + tf.add_n([tf.reduce_sum(c*a) for c, a in zip(self.ca_, self.a_)]))
        self.theta_ = tf1.trainable_variables()
        self.opt = tf1.train.AdamOptimizer(0.001)
        gv = [(g, v) for g, v in zip(tf1.gradients(surrogate, self.theta_), self.theta_)
              if g is not None]
        self.grads_ = gv
        self.train_step = self.opt.apply_gradients(gv)

        self.theta_cvx_ = [v for v in self.theta_ if 'proj' in v.name and 'W:' in v.name]
        self.makeCvx = [v.assign(tf.abs(v)/10.) for v in self.theta_cvx_]
        self.proj = [v.assign(tf.maximum(v, 0)) for v in self.theta_cvx_]

    # --- architectures: same as synthetic-cls/icnn.py ------------------------
    def f_ficnn(self, x, y, reuse=False):
        xy = tf.concat((x, y), 1)
        prevZ, preacts = None, []
        for i, sz in enumerate([200, 200, 1]):
            z_add = [fc(xy, sz, 'z_x{}'.format(i), reuse)]
            if prevZ is not None:
                z_add.append(fc(prevZ, sz, 'z_z{}_proj'.format(i), reuse, bias=False))
            if sz != 1:
                a = tf.add_n(z_add)
                preacts.append(a)
                z = tf.nn.relu(a)
            prevZ = z
        # As in the original, the sz == 1 layer is built but unused: the energy
        # is the sum of the last hidden layer (z_k = 1^T z_{k-1} in the QP).
        return tf.reduce_sum(z, 1), preacts

    def f_picnn(self, x, y, reuse=False):
        prevZ, prevU, preacts = None, x, []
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
                preacts.append(z)
                z = tf.nn.relu(z)
            prevU, prevZ = u, z
        return tf.reshape(z, [-1]), preacts

    # --- QP solve ---------------------------------------------------------------
    def _g(self, X, Y):
        g, H = self.sess.run([self.g_, self.H_], {self.x_: X, self.y_: Y.reshape(-1, 1)})
        return g.ravel().astype(np.float64), H.ravel().astype(np.float64)

    def solve(self, X, tol=1e-9, maxIter=200):
        """Minimize phi(y) for each row of X: safeguarded Newton inside a bracket.
        phi' is increasing (phi is strongly convex), so the bracket always
        contains the unique minimizer; Newton is exact on each quadratic piece."""
        n = X.shape[0]
        lo, hi = np.full(n, self.yhat - 1.), np.full(n, self.yhat + 1.)
        for _ in range(60):  # expand the bracket until phi'(lo) < 0 < phi'(hi)
            glo, _ = self._g(X, lo); ghi, _ = self._g(X, hi)
            bl, bh = glo >= 0, ghi <= 0
            if not (bl.any() or bh.any()):
                break
            w = hi - lo
            lo[bl] -= 2*w[bl]; hi[bh] += 2*w[bh]
        y = np.clip(np.full(n, self.yhat), lo, hi)
        it = 0
        for it in range(maxIter):
            g, H = self._g(X, y)
            lo = np.where(g < 0, y, lo); hi = np.where(g > 0, y, hi)
            done = (np.abs(g) < tol) | (hi - lo < 1e-12*(1 + np.abs(y)))
            if done.all():
                break
            yn = y - g/np.where(H > 0, H, np.nan)
            bad = ~np.isfinite(yn) | (yn <= lo) | (yn >= hi)
            yn = np.where(bad, 0.5*(lo + hi), yn)
            y = np.where(done, y, yn)
        g, H = self._g(X, y)
        kink = np.abs(g) >= tol   # converged by bracket width onto a kink of phi
        self.last_stats = {'iters': it+1, 'kinks': int(kink.sum()),
                           'max_abs_grad_smooth': float(np.abs(g[~kink]).max(initial=0))}
        return y, g, H, kink

    def predict(self, X):
        return self.solve(X)[0]

    # --- QP gradient (KKT / implicit differentiation) -----------------------------
    def kink_units(self, X, y):
        """For kink examples: the hidden unit whose pre-activation is ~0 at y*."""
        A = self.sess.run(self.a_, {self.x_: X, self.y_: y.reshape(-1, 1)})
        flat = np.concatenate([np.abs(a) for a in A], 1)
        j = flat.argmin(1)
        masks, off = [], 0
        for a in A:
            m = np.zeros_like(a)
            sel = (j >= off) & (j < off + a.shape[1])
            m[np.where(sel)[0], j[sel] - off] = 1.
            masks.append(m); off += a.shape[1]
        return masks

    def train_feed(self, X, Y):
        y, g, H, kink = self.solve(X)
        dl_dy = 2.*(y - Y.ravel())/len(y)                 # d mean((y*-Y)^2) / d y*
        cg = np.where(kink, 0., dl_dy/np.where(kink, 1., H))
        masks = self.kink_units(X, y)
        for m in masks:
            m[~kink] = 0.
        fd = {self.x_: X, self.y_: y.reshape(-1, 1), self.cg_: cg.reshape(-1, 1)}
        fd.update({p: m for p, m in zip(self.kink_mask_, masks)})
        dad = self.sess.run(self.dad_dy_, fd).ravel()
        ca_scale = np.where(kink, dl_dy/np.where(kink & (dad != 0), dad, 1.), 0.)
        fd.update({c: m*ca_scale[:, None] for c, m in zip(self.ca_, masks)})
        return fd, y

    # --- explicit QP (for --verify and as documentation) ---------------------------
    def build_qp(self, x):
        """Return [(Wz_i, Wy_i, b_i)] for i = 0..k-1 for one input x, so that
        layer i+1 is z_{i+1} >= Wz_i z_i + Wy_i y + b_i (Wz_0 is None)."""
        V = {v.name: val for v, val in zip(self.theta_, self.sess.run(self.theta_))}
        x = x.reshape(1, -1).astype(np.float64)
        relu = lambda t: np.maximum(t, 0.)
        if self.model == 'ficnn':
            L = []
            for i in range(2):
                Wx, bx = V['z_x%d/W:0' % i], V['z_x%d/b:0' % i]
                Wz = V['z_z%d_proj/W:0' % i].T if i > 0 else None
                L.append((Wz, Wx[2:, :].T, (x @ Wx[:2, :] + bx).ravel()))
            L.append((np.ones((1, 200)), np.zeros((1, 1)), np.zeros(1)))  # z_k = 1^T z_2
            return L
        L, prevU = [], x
        us = []
        for i in range(2):
            us.append(relu(prevU @ V['u%d/W:0' % i] + V['u%d/b:0' % i])); prevU = us[-1]
        prevU = x
        for i in range(3):
            yu = (prevU @ V['z%d_yu_u/W:0' % i] + V['z%d_yu_u/b:0' % i]).ravel()  # (1,)
            Wy = (V['z%d_yu/W:0' % i] * yu[:, None]).T                          # (sz, 1)
            b = (prevU @ V['z%d_u/W:0' % i] + V['z%d_u/b:0' % i]).ravel()
            Wz = None
            if i > 0:
                zu = relu(prevU @ V['z%d_zu_u/W:0' % i] + V['z%d_zu_u/b:0' % i]).ravel()
                Wz = (V['z%d_zu_proj/W:0' % i] * zu[:, None]).T                 # >= 0
            L.append((Wz, Wy, b))
            if i < 2:
                prevU = us[i]
        return L

    def verify(self, X, n=10):
        import cvxpy as cp
        y_ours = self.predict(X[:n])
        out = []
        for e in range(n):
            L = self.build_qp(X[e])
            y = cp.Variable(1)
            zs = [cp.Variable(Wy.shape[0]) for (_, Wy, _) in L]   # z_1..z_k
            cons, prev = [], None
            for i, (Wz, Wy, b) in enumerate(L):
                rhs = Wy @ y + b + (Wz @ prev if Wz is not None else 0)
                cons.append(zs[i] >= rhs)
                if i < len(L) - 1:
                    cons.append(zs[i] >= 0)
                prev = zs[i]
            obj = (cp.sum(zs[-1]) + self.lam/2*cp.sum_squares(y - self.yhat)
                   + self.mu/2*sum(cp.sum_squares(z) for z in zs[:-1]))
            prob = cp.Problem(cp.Minimize(obj), cons)
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10,
                       tol_feas=1e-10)
            phi_ours = float(self.sess.run(self.phi_, {self.x_: X[e:e+1],
                                                       self.y_: [[y_ours[e]]]})[0])
            out.append({'y_cvxpy': float(y.value[0]), 'y_ours': float(y_ours[e]),
                        'obj_cvxpy': float(prob.value), 'obj_ours': phi_ours})
        return out

    # --- training -------------------------------------------------------------
    def train(self, args, save, X, Y):
        self.sess.run(tf1.global_variables_initializer())
        self.sess.run(self.makeCvx)
        f = open(os.path.join(save, 'train.csv'), 'w')
        w = csv.writer(f)
        w.writerow(['iter', 'loss', 'acc', 'solver_iters', 'kinks'])
        best, t0 = None, time.time()
        for i in range(args.nEpoch):
            fd, yn = self.train_feed(X, Y)
            mse = float(np.mean((yn - Y.ravel())**2))
            acc = float(np.mean((yn > 0.5) == (Y.ravel() > 0.5)))
            self.sess.run(self.train_step, fd)
            self.sess.run(self.proj)
            w.writerow((i, mse, acc, self.last_stats['iters'], self.last_stats['kinks']))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default='work-qp')
    p.add_argument('--nEpoch', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', default='picnn', choices=['picnn', 'ficnn'])
    p.add_argument('--dataset', default='moons', choices=['moons', 'circles', 'linear'])
    p.add_argument('--lam', type=float, default=0.1, help='weight of lam/2 ||y - yhat||^2')
    p.add_argument('--mu', type=float, default=0.01, help='weight of mu/2 sum ||z_i||^2')
    p.add_argument('--yhat', type=float, default=0.5)
    p.add_argument('--verify', type=int, default=0,
                   help='after training, solve N QPs with cvxpy and compare')
    args = p.parse_args()

    npr.seed(args.seed)
    tf1.set_random_seed(args.seed)
    save = os.path.join(args.save, '{}.{}.lam{}.mu{}'.format(args.model, args.dataset,
                                                             args.lam, args.mu))
    shutil.rmtree(save, ignore_errors=True)
    os.makedirs(save)
    X, Y = make_data(args.dataset)
    cfg = tf1.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)
    with tf1.Session(config=cfg) as sess:
        m = Model(X.shape[1], sess, args.model, args.lam, args.mu, args.yhat)
        res = m.train(args, save, X, Y)
        if args.verify:
            res['verify_results'] = m.verify(X, args.verify)
    res.update(vars(args))
    with open(os.path.join(save, 'result.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
