#!/usr/bin/env python3
"""Error-rate loss for the decision tokens (user's two-class loss, 2026-12-13, generalized to K classes).

The user's Keras loss, for two classes:   fnr + fpr + |fnr - fpr| ** alpha
  fnr = error rate on the positives, fpr = error rate on the negatives (soft: from predicted probabilities).
  With alpha = 1 it equals 2 * max(fnr, fpr). Built from rates, not counts, so a rare class weighs as much as a
  common one.

K classes: e_c = error rate on class c (1 - the mean probability given to the right class), and
  loss = sum_c e_c + sum_{i<j} |e_i - e_j| ** alpha          (K = 2 gives exactly the formula above)

In training, the loss applies only at the decision token (the phishing verdict word), on the probabilities of the
K outcome groups (malicious = phishing/scam/malware, spam, legitimate), renormalized over those groups' tokens; it
is added to the normal cross-entropy: total = CE + lambda * rate_loss. The normal loss still trains every token.

A training step holds only a few verdicts and a class is often missing; the user's formula then sees tpr = 0 for
the missing class and pushes the wrong way (with no positives and alpha > 1 it raises the false-positive rate).
So RateLoss keeps the user's exact form on every batch, and only fills in the missing classes:
  * a class present in the batch: its exact error rate (as in the user's code), always in [0, 1];
  * a class missing from the batch: its running-average error rate, as a constant (no gradient, no wrong push);
  * the imbalance term is the real |e_i - e_j| ** alpha, never negative (the user's reason for the absolute
    value); the gap is floored at 1e-4 so alpha < 1 has no infinite slope at equal rates.
So the loss is always >= 0 (tested).
"""
import torch


def rate_loss_exact(p, y, alpha=1.0):
    """The formula on one batch (for tests and the two-class check). p: [N, K] probabilities, y: [N] labels."""
    K = p.shape[1]
    e = []
    for c in range(K):
        m = (y == c).float()
        e.append(1 - (m * p[:, c]).sum() / (m.sum() + 1e-7))
    e = torch.stack(e)
    pen = sum(torch.abs(e[i] - e[j]) ** alpha for i in range(K) for j in range(i + 1, K))
    return e.sum() + pen


class RateLoss:
    """Running-estimate version for training (see the module docstring)."""

    def __init__(self, priors, alpha=1.0, momentum=0.98):
        self.prior = torch.tensor(priors, dtype=torch.float32)
        self.prior = self.prior / self.prior.sum()
        self.alpha, self.mom = alpha, momentum
        self.ema = None

    def __call__(self, p, y):
        """p: [N, K] probabilities at the decision tokens in this step, y: [N] labels. Returns a scalar >= 0."""
        if p.numel() == 0:
            return p.sum() * 0
        K = p.shape[1]
        onehot = torch.nn.functional.one_hot(y, K).float()
        cnt = onehot.sum(0)
        rate = 1 - (onehot * p).sum(0) / cnt.clamp(min=1)          # exact per-class error rate, in [0, 1]
        with torch.no_grad():
            if self.ema is None:
                self.ema = torch.where(cnt > 0, rate, torch.full_like(rate, 0.5)).detach()
            else:
                self.ema = torch.where(cnt > 0, self.mom * self.ema + (1 - self.mom) * rate, self.ema).detach()
        e = torch.where(cnt > 0, rate, self.ema)                     # missing class: its running rate, constant
        pen = p.sum() * 0
        for i in range(K):
            for j in range(i + 1, K):
                pen = pen + (e[i] - e[j]).abs().clamp(min=1e-4) ** self.alpha
        return e.sum() + pen


def _test():
    import random
    torch.manual_seed(0)
    random.seed(0)
    # 1. two classes: equals the user's Keras formula (class 1 = positive: e_1 = fnr, e_0 = fpr)
    for alpha in (0.5, 1.0, 2.0):
        yb = torch.tensor([random.randint(0, 1) for _ in range(64)])
        pp = torch.rand(64)                    # P(positive)
        p = torch.stack([1 - pp, pp], 1)
        yt = yb.float()
        tpr = (yt * pp).sum() / (yt.sum() + 1e-7)
        tnr = ((1 - yt) * (1 - pp)).sum() / ((1 - yt).sum() + 1e-7)
        keras = (1 - tpr) + (1 - tnr) + abs((1 - tpr) - (1 - tnr)) ** alpha
        ours = rate_loss_exact(p, yb, alpha)
        assert abs(float(keras - ours)) < 1e-5, (alpha, float(keras), float(ours))
    # 2. alpha = 1: equals 2 * max(fnr, fpr)
    e0, e1 = 1 - p[yb == 0, 0].mean(), 1 - p[yb == 1, 1].mean()
    assert abs(float(rate_loss_exact(p, yb, 1.0) - 2 * max(e0, e1))) < 1e-5
    # 3. training version: finite with a class missing, and gradient descent lowers the worst class's error
    logits = torch.zeros(200, 3, requires_grad=True)
    y = torch.tensor([0] * 120 + [1] * 60 + [2] * 20)    # imbalanced, like the verdicts
    rl = RateLoss([0.6, 0.3, 0.1], alpha=1.0)
    opt = torch.optim.SGD([logits], lr=5.0)
    for alpha in (0.5, 1.0, 2.0):  # never negative, for any batch mix
        r2 = RateLoss([0.6, 0.3, 0.1], alpha=alpha)
        for _ in range(500):
            idx = torch.randint(0, 200, (random.randint(1, 8),))
            assert float(r2(torch.softmax(torch.randn(len(idx), 3) * 4, 1), y[idx])) >= 0
    for step in range(200):
        idx = torch.randint(0, 200, (8,))                  # small batches: classes often missing
        loss = rl(torch.softmax(logits[idx], 1), y[idx])
        assert torch.isfinite(loss) and float(loss) >= 0, float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pr = torch.softmax(logits, 1)
        errs = [float(1 - pr[y == c, c].mean()) for c in range(3)]
    assert max(errs) < 0.5, errs
    print("ok: two-class == Keras formula (alpha 0.5, 1, 2); alpha 1 == 2*max; never negative; small batches train; final per-class errors",
          [round(x, 3) for x in errs])


if __name__ == "__main__":
    _test()
