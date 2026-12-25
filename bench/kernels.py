"""Decode attention kernels."""

import math
import numpy as np


def attention_scores(q, K):
    """Score every stored token against the new token's query.

    q: shape (d,)     the query of the new token
    K: shape (L, d)   one key per earlier token
    returns: shape (L,), one score per earlier token
    """
    d = q.shape[0]
    return (np.dot(q, K.T)) / math.sqrt(d)