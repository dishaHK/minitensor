import numpy as np
from minitensor.ir import Graph, evaluate
from minitensor.passes import dce, fold_constants, fuse, optimize


def test_dce_removes_unused_nodes():
    g = Graph()
    x = g.input("x")
    y = g.relu(x)
    g.relu(g.relu(x))            # dead branch
    new, outs = dce(g, y)
    assert len(new.nodes) == 2   # input + relu only


def test_constant_folding():
    g = Graph()
    x = g.input("x")
    c = g.const(2.0) * g.const(3.0)
    y = x * c
    new, outs = fold_constants(g, y)
    assert len(new.nodes) == 3   # x, const(6), mul
    consts = [n.value for n in new.nodes if n.op == "const"]
    assert len(consts) == 1 and float(consts[0]) == 6.0
    X = np.random.randn(4)
    assert np.allclose(evaluate(new, outs[0], {"x": X}), X * 6.0)


def test_fusion_rewrites_linear_relu():
    g = Graph()
    x, w, b = g.input("x"), g.input("w"), g.input("b")
    y = g.relu(x @ w + b)
    new, outs = fuse(g, y)
    ops = [n.op for n in new.topo_order(outs)]
    assert "fused_linear_relu" in ops
    assert "matmul" not in ops and "add" not in ops
    feed = {"x": np.random.randn(4, 3), "w": np.random.randn(3, 5), "b": np.random.randn(5)}
    assert np.allclose(evaluate(g, y, feed), evaluate(new, outs[0], feed))


def test_fusion_skipped_when_intermediate_is_reused():
    g = Graph()
    x, w, b = g.input("x"), g.input("w"), g.input("b")
    h = x @ w + b
    y = g.relu(h) + h            # h has two users, so fusing would be unsafe
    new, outs = fuse(g, y)
    assert "fused_linear_relu" not in [n.op for n in new.topo_order(outs)]


def test_optimize_preserves_results():
    g = Graph()
    x, w1, b1, w2, b2 = (g.input(n) for n in ["x", "w1", "b1", "w2", "b2"])
    h = g.relu(x @ w1 + b1)
    out = h @ w2 + b2
    feed = {"x": np.random.randn(6, 4), "w1": np.random.randn(4, 8),
            "b1": np.random.randn(8), "w2": np.random.randn(8, 3), "b2": np.random.randn(3)}
    new, outs = optimize(g, out)
    assert np.allclose(evaluate(g, out, feed), evaluate(new, outs[0], feed))
    assert "fused_linear_relu" in [n.op for n in new.topo_order(outs)]