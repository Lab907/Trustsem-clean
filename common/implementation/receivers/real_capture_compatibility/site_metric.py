"""Receiver-local RF template metric shared by the capture and simulation experiments."""
import numpy as np


def whiteners(training):
    result = {}
    for name in training[0]:
        residual = np.vstack([x[name] - np.median(x[name], axis=0) for x in training])
        scale = np.maximum(np.median(abs(residual), axis=0) * 1.4826, 1e-5)
        z = np.clip(residual / scale, -4, 4)
        eig, ax = np.linalg.eigh(z.T @ z / len(z))
        result[name] = (ax / np.sqrt(.75 * eig.clip(0) + .25)) / scale[:, None]
    return result


def template_distances(refs, background, q, fields, white):
    all_d = []
    for field in fields:
        w = white[field]
        groups = [ref[field] @ w for ref in refs] + [background[field] @ w]
        center = np.stack([np.median(g, axis=0) for g in groups])
        within = np.stack([np.median(abs(g-m), axis=0)**2 for g, m in zip(groups, center)])
        # Rank coordinates by local between-to-within dispersion; clip so one coordinate
        # with four very similar enrollment examples cannot dominate the score.
        reliability = np.clip(np.var(center, axis=0) / (.35+within.mean(0)), .1, 4.)
        qv = q[field] @ w
        per_id = []
        for g, c, spread in zip(groups[:-1], center[:-1], within[:-1]):
            squared = (qv-c)**2 / (.4+1.32*spread)
            d = np.average(np.log1p(squared), axis=1, weights=reliability)
            gerr = np.average(np.log1p((g-c)**2/(.4+1.32*spread)), axis=1, weights=reliability)
            per_id.append(d / (.15 + np.median(gerr)))
        all_d.append(np.column_stack(per_id))
    return np.mean(all_d, axis=0)
