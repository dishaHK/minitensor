import numpy as np
from minitensor.ir import Graph, evaluate
from minitensor.autodiff import gradients


def numerical_grad(f, x, eps=1e-6):
    """Central finite differences of scalar f w.r.t. array x."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = f()
        x[idx] = orig - eps
        minus = f()
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def test_mlp_gradients_match_numerical():
    np.random.seed(0)
    g = Graph()
    x, w1, b1, w2, b2 = (g.input(n) for n in ["x", "w1", "b1", "w2", "b2"])
    h = g.relu(x @ w1 + b1)
    logits = h @ w2 + b2
    labels = np.eye(3)[[0, 1, 2, 1, 0]]
    loss = g.softmax_xent(logits, labels)

    feed = {
        "x": np.random.randn(5, 4),
        "w1": np.random.randn(4, 6) * 0.5,
        "b1": np.random.randn(6) * 0.1,
        "w2": np.random.randn(6, 3) * 0.5,
        "b2": np.random.randn(3) * 0.1,
    }

    params = [w1, b1, w2, b2]
    grad_nodes = gradients(g, loss, params)
    analytic = evaluate(g, grad_nodes, feed)

    for p, a in zip(params, analytic):
        num = numerical_grad(lambda: float(evaluate(g, loss, feed)), feed[p.name])
        assert a.shape == feed[p.name].shape
        assert np.allclose(a, num, atol=1e-5), f"gradient mismatch for {p.name}"


def test_matmul_gradient_simple():
    g = Graph()
    a, b = g.input("a"), g.input("b")
    z = a @ b
    loss = g.softmax_xent(z, np.eye(2))
    feed = {"a": np.random.randn(2, 3), "b": np.random.randn(3, 2)}
    ga, gb = gradients(g, loss, [a, b])
    ra, rb = evaluate(g, [ga, gb], feed)
    for node, grad in ((a, ra), (b, rb)):
        num = numerical_grad(lambda: float(evaluate(g, loss, feed)), feed[node.name])
        assert np.allclose(grad, num, atol=1e-5)