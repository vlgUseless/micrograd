import math
import random

from micrograd.engine import Value


def numgrad(f, x, eps=1e-6):
    xp, xm = x + eps, x - eps
    return (f(Value(xp)).data - f(Value(xm)).data) / (2 * eps)


def test_tanh_grad_matches_numeric():
    for x in [-3, -1, 0, 1, 3]:
        v = Value(x)
        y = v.tanh()
        y.backward()
        assert abs(v.grad - (1 - math.tanh(x) ** 2)) < 1e-6


def test_basic_chain_rule_analytic():
    a, b = Value(3.0), Value(-4.0)
    y = (a * b + a + 2) / b
    y.backward()
    assert y.data == 1.75  # 3 - 3/4 - 1/2
    assert abs(a.grad - 0.75) < 1e-9  # 1 + 1/b
    assert abs(b.grad - (-0.3125)) < 1e-9  # -(a+2)/b^2


def test_pow_backward():
    x = Value(2.0)
    y = x ** 3
    y.backward()
    assert x.grad == 12.0


def test_random_scalar_expr_vs_numeric():
    rng = random.Random(0)

    def f(v):
        x = v
        return (x * x + 0.3 * x - 1.0) / (1.0 + 0.5 * x * x).tanh()

    for x in [rng.uniform(-2, 2) for _ in range(5)]:
        v = Value(x)
        y = f(v)
        y.backward()
        ng = numgrad(f, x)
        assert math.isclose(v.grad, ng, rel_tol=1e-5, abs_tol=1e-5)
