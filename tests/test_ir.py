import numpy as np
from minitensor.ir import Graph, evaluate


def test_linear_relu():
    g = Graph()
    x, w, b = g.input("x"), g.input("w"), g.input("b")
    y = g.relu(x @ w + b)
    X = np.random.randn(4, 3)
    W = np.random.randn(3, 5)
    B = np.random.randn(5)
    out = evaluate(g, y, {"x": X, "w": W, "b": B})
    assert np.allclose(out, np.maximum(X @ W + B, 0))


def test_topo_order_skips_unused_nodes():
    g = Graph()
    x = g.input("x")
    used = g.relu(x)
    unused = g.relu(x)
    order = g.topo_order(used)
    assert used in order and unused not in order
    assert order.index(x) < order.index(used)


def test_softmax_xent_is_positive_scalar():
    g = Graph()
    z = g.input("z")
    loss = g.softmax_xent(z, np.eye(3))
    out = evaluate(g, loss, {"z": np.random.randn(3, 3)})
    assert out.shape == () and out > 0