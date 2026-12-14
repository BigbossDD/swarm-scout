"""Small-sample statistics for mission success rates (no SciPy needed)."""
import math


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher_exact(k1, n1, k2, n2):
    """Two-sided Fisher's exact test p-value for k1/n1 vs k2/n2 successes."""
    K, N = k1 + k2, n1 + n2

    def p(k):                                    # hypergeometric P(first group has k successes)
        return math.comb(K, k) * math.comb(N - K, n1 - k) / math.comb(N, n1)
    obs = p(k1)
    lo, hi = max(0, K - n2), min(K, n1)
    return min(1.0, sum(p(k) for k in range(lo, hi + 1) if p(k) <= obs * (1 + 1e-9)))
