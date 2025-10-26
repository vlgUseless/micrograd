import random

from micrograd.engine import Value
from micrograd.nn import MLP


def test_mlp_trains_xor_stably():
    # Делаем детерминированной инициализацию
    random.seed(42)

    mlp = MLP(2, [4, 1])

    data = [([Value(0.0), Value(0.0)], Value(0.0)),
            ([Value(0.0), Value(1.0)], Value(1.0)),
            ([Value(1.0), Value(0.0)], Value(1.0)),
            ([Value(1.0), Value(1.0)], Value(0.0))]

    def epoch():
        loss = Value(0.0)
        for x, y in data:
            loss = loss + (mlp(x) - y) ** 2
        mlp.zero_grad()
        loss.backward()
        # SGD
        for p in mlp.parameters():
            p.data -= 0.1 * p.grad
        return float(loss.data)

    losses = [epoch() for _ in range(60)]
    l0, l_end = losses[0], losses[-1]
    ratio = l0 / max(l_end, 1e-12)

    assert l_end <= min(losses) + 1e-12

    assert ratio >= 3.0, f"expected ~3x decrease, got l0={l0:.4f}, lend={l_end:.4f}, ratio={ratio:.2f}"

    n = len(losses)
    mid = n // 2

    head = sum(losses[:mid]) / max(mid, 1)
    tail = sum(losses[mid:]) / max(n - mid, 1)

    assert tail < head, f"trend not convincing: head={head:.4f}, tail={tail:.4f}"
