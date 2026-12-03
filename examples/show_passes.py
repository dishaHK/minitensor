from minitensor.ir import Graph
from minitensor.passes import optimize

g = Graph()
x, w1, b1, w2, b2 = (g.input(n) for n in ["x", "w1", "b1", "w2", "b2"])
scale = g.const(2.0) * g.const(0.5)          # foldable constant
h = g.relu(x @ w1 + b1)
out = (h @ w2 + b2) * scale
g.relu(x)                                     # dead node
optimize(g, out, verbose=True)