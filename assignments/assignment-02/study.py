"""Training and paired, validation-locked evaluation."""
import random
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score as ap, precision_recall_curve, confusion_matrix
from detectors import score, MODELS


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)


def threshold(y, p):
    prec, rec, cuts = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(cuts[f1[:-1].argmax()])


def train(net, x, y, xv, yv, kind, vocab, length):
    target = torch.tensor(np.asarray(y), dtype=torch.float32)
    ratio = (target == 0).sum() / target.sum()
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=ratio)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    history, best = [], -1
    for epoch in range(1, 11):
        net.train()
        total = 0
        for idx in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            value = loss(net(x[idx]), target[idx])
            value.backward()
            opt.step()
            total += value.item() * len(idx)
        valid = score(net, xv)
        metric = ap(yv, valid)
        history.append((epoch, total / len(x), metric))
        print('epoch %2d   loss %.5f   validation AP %.7f' % history[-1])
        pd.DataFrame(history, columns=['epoch','loss','AP']).to_csv(
            f'results/{kind}_history.csv', index=False)
        if metric > best:
            best, saved, at = metric, deepcopy(net.state_dict()), epoch
            cut = threshold(yv, valid)
        elif epoch - at >= 2:
            break
    net.load_state_dict(saved)
    torch.save(dict(weights=saved, vocab=vocab, length=length, threshold=cut,
                    epoch=at), MODELS / (kind + '.pt'))
    print('Best epoch', at, 'threshold', cut)
    return cut


def evaluate(y, p, cut):
    tn, fp, fn, tp = confusion_matrix(y, p >= cut, labels=[0,1]).ravel()
    return dict(AP=ap(y,p), F1=2*tp/max(2*tp+fp+fn,1), precision=tp/max(tp+fp,1),
                recall=tp/max(tp+fn,1), FPR=fp/max(fp+tn,1),
                TN=tn, FP=fp, FN=fn, TP=tp, threshold=cut)
