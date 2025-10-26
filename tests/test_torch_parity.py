import math
import random

import pytest

torch = pytest.importorskip("torch")
torch.set_default_dtype(torch.float64)  # точнее сравнение

from micrograd.engine import Value
from micrograd.nn import MLP


def _val(x):  # удобная обёртка
    return Value(float(x))


def test_scalar_grads_match_torch():
    # Случайное, но детерминированное
    random.seed(42)

    for _ in range(5):
        a = random.uniform(-2, 2)
        b = random.uniform(-2, 2)

        # ---- micrograd ----
        A, B = _val(a), _val(b)
        # пример составной функции: f(a,b) = tanh((a*b + a - b) / (1 + a**2))
        mg = ((A * B + A - B) / (Value(1.0) + A ** 2)).tanh()
        mg.backward()
        da_mg, db_mg = A.grad, B.grad
        f_mg = mg.data

        # ---- torch ----
        ta = torch.tensor(a, requires_grad=True)
        tb = torch.tensor(b, requires_grad=True)
        tt = torch.tanh(((ta * tb + ta - tb) / (1.0 + ta ** 2)))
        tt.backward()
        da_th, db_th = float(ta.grad), float(tb.grad)
        f_th = float(tt.detach())

        # Сравниваем значения и производные
        assert math.isclose(f_mg, f_th, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(da_mg, da_th, rel_tol=5e-7, abs_tol=5e-7)
        assert math.isclose(db_mg, db_th, rel_tol=5e-7, abs_tol=5e-7)


def test_mlp_step_matches_torch_tanh():
    # Проверяем forward/backward для маленькой MLP с tanh, задав одинаковые параметры в micrograd и torch.
    rng = random.Random(0)

    # --- micrograd model: 2 -> 1
    mlp = MLP(2, [1])

    # Считываем параметры и принудительно задаём им фиксированные значения (w1, w2, b) для одного нейрона:
    params = mlp.parameters()
    assert len(params) == 3
    w1, w2, b = params
    w1.data = rng.uniform(-1, 1)
    w2.data = rng.uniform(-1, 1)
    b.data = rng.uniform(-1, 1)

    # --- torch "эквивалент": один линейный слой + tanh
    lin = torch.nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        lin.weight[:] = torch.tensor([[w1.data, w2.data]], dtype=torch.float64)
        lin.bias[:] = torch.tensor([b.data], dtype=torch.float64)

    # один батч из пары примеров
    x1, x2 = (0.2, 0.7), (1.0, -0.5)
    y1, y2 = 1.0, 0.0

    # ---- micrograd forward ----
    Xmg = [([_val(x1[0]), _val(x1[1])], _val(y1)),
           ([_val(x2[0]), _val(x2[1])], _val(y2))]
    loss_mg = Value(0.0)
    for x, y in Xmg:
        loss_mg = loss_mg + (mlp(x) - y) ** 2

    # backward + один шаг
    mlp.zero_grad()
    loss_mg.backward()
    lr = 0.05
    for p in mlp.parameters():
        p.data -= lr * p.grad

    # ---- torch forward ----
    xt = torch.tensor([x1, x2], dtype=torch.float64, requires_grad=False)
    yt = torch.tensor([[y1], [y2]], dtype=torch.float64)
    out = torch.tanh(lin(xt))
    loss_th = torch.sum((out - yt) ** 2)
    loss_th.backward()
    with torch.no_grad():
        lin.weight -= lr * lin.weight.grad
        lin.bias -= lr * lin.bias.grad

    # Сравнение лоссов после шага (должны быть очень близки)
    assert math.isclose(float(loss_mg.data), float(loss_th.detach()),
                        rel_tol=1e-6, abs_tol=1e-6)

    # Сравним сами параметры после шага
    w1_th, w2_th = [t.item() for t in lin.weight.detach()[0]]
    b_th = lin.bias.detach().item()
    assert math.isclose(w1.data, w1_th, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(w2.data, w2_th, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(b.data, b_th, rel_tol=1e-6, abs_tol=1e-6)
