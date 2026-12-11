"""Data-generating processes S1-S4. Each returns (x, y) for a sample of size n."""
import numpy as np


def gen_s1(n, rng, sigma=1.0):
    """S1 well-specified: Y = 1 + 2X + sigma * N(0,1).  (sigma > 1 is used by E2.)"""
    x = rng.uniform(-1, 1, n)
    return x, 1 + 2 * x + sigma * rng.normal(size=n)


def gen_s2(n, rng):
    """S2 heavy tails: eps ~ t3 / sqrt(3), so Var(eps) = 1 as in S1."""
    x = rng.uniform(-1, 1, n)
    return x, 1 + 2 * x + rng.standard_t(3, size=n) / np.sqrt(3)


def gen_s3(n, rng):
    """S3 misspecified: true mean has 2X^2, but we fit (1, X) only."""
    x = rng.uniform(-1, 1, n)
    return x, 1 + 2 * x + 2 * x**2 + rng.normal(size=n)


def gen_s4(n, rng):
    """S4 heteroskedastic: sd(eps | X) = 0.3 + 1.5|X|."""
    x = rng.uniform(-1, 1, n)
    return x, 1 + 2 * x + (0.3 + 1.5 * np.abs(x)) * rng.normal(size=n)


SCENARIOS = {"S1": gen_s1, "S2": gen_s2, "S3": gen_s3, "S4": gen_s4}


def s4_true_mean(x):
    return 1 + 2 * x


def s4_true_sd(x):
    return 0.3 + 1.5 * np.abs(x)
