import numpy as np
from scipy import linalg


def _tokenize(text):
    if not text:
        return []
    return text.lower().strip().split()


def _f1(overlap, pred_total, true_total):
    if overlap <= 0 or pred_total <= 0 or true_total <= 0:
        return 0.0
    precision = overlap / pred_total
    recall = overlap / true_total
    return (2 * precision * recall) / (precision + recall)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        print(f"Singular J-FTSD covariance product; adding {eps} to the diagonal.")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def _lcs_length(cand, ref):
    if not cand or not ref:
        return 0

    dp = [[0] * (len(ref) + 1) for _ in range(len(cand) + 1)]
    for i, token_c in enumerate(cand, start=1):
        for j, token_r in enumerate(ref, start=1):
            if token_c == token_r:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l(candidate, reference):
    tokens = _tokenize(candidate)
    reference_tokens = _tokenize(reference)
    overlap = _lcs_length(tokens, reference_tokens)
    return _f1(overlap, len(tokens), len(reference_tokens))
