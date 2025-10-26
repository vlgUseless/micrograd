# micrograd

A pocket-size autograd engine with a tiny `nn` on top. Reverse-mode backprop on scalar `Value`s and a 
minimal MLP — clean, dependency-free, and great for learning.

**What’s inside**
- Autograd core: scalar `Value`, graph building by operator overloading, `backward()` via topological order
- Tiny NN: `Neuron`, `Layer`, `MLP` that operate on `Value`s
- Small codebase: a few hundred lines, pure Python

## Installation

```bash
git clone https://github.com/vlgUseless/micrograd
cd micrograd
# optional: create a venv
# python -m venv .venv && source .venv/bin/activate   # (Linux/macOS)
# .venv\Scripts\activate                              # (Windows)
pip install -e .
```

## Quickstart
```python
from micrograd.engine import Value
from micrograd.nn import MLP

model = MLP(2, [4, 1])
data = [
  ([Value(0.0), Value(0.0)], Value(0.0)),
  ([Value(0.0), Value(1.0)], Value(1.0)),
  ([Value(1.0), Value(0.0)], Value(1.0)),
  ([Value(1.0), Value(1.0)], Value(0.0)),
]

for step in range(60):
  loss = Value(0.0)
  for x, y in data:
    loss = loss + (model(x) - y) ** 2
  model.zero_grad()
  loss.backward()
  for p in model.parameters():
    p.data -= 0.1 * p.grad

print("loss:", loss.data)
```

## API

### `engine.Value`

- **Attributes**
    - `data` — float value
    - `grad` — accumulated gradient (float)
- **Ops**: `+`, `-`, `*`, `/`, `**`, unary `-`, `tanh()`
- **Autograd**
    - Build a graph implicitly by composing operations
    - Call `loss.backward()` to populate gradients throughout the graph

### `nn.Neuron` / `nn.Layer` / `nn.MLP`

- **Construction**
    - `Neuron(nin)` — a single neuron with `nin` inputs
    - `Layer(nin, nout)` — `nout` neurons of size `nin`
    - `MLP(nin, [h1, ..., nout])` — multi-layer perceptron
- **Call**
    - `mlp([Value(...), ...]) -> Value` (or list of `Value`s if `nout > 1`)
- **Utilities**
    - `parameters()` — iterable of all learnable `Value`s
    - `zero_grad()` — set `grad = 0.0` for all parameters

## Tracing / visualization
You can visualize the computation graph of any `Value` — handy to debug backprop.

> Requires the `graphviz` Python package **and** the Graphviz binary (`dot`) installed on your system.

```python
from micrograd.engine import Value
from micrograd.nn import Neuron

n = Neuron(2)
x = [Value(1.0), Value(-2.0)]
y = n(x)
y.backward()

dot = draw_dot(y)
```

![](gout.svg)

## Running tests

The suite has two parts:
- **Core sanity tests** (no heavy deps): autograd math and tiny MLP training
- **Optional PyTorch parity tests**: compare values/gradients with `torch` (auto-skipped if `torch` is not installed)

```bash
pytest -q
```

