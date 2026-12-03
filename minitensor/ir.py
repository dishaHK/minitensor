"""Graph IR and reference interpreter for MiniTensor."""
import numpy as np


class Node:
    """One operation in the computation graph."""

    def __init__(self, graph, node_id, op, inputs, value=None, name=None, attrs=None):
        self.graph = graph
        self.id = node_id
        self.op = op
        self.inputs = list(inputs)
        self.value = value          # only used by 'const'
        self.name = name            # only used by 'input' (feed key)
        self.attrs = attrs or {}    # e.g. {"axis": 0}

    # operator overloads so you can write  relu(x @ w + b)
    def __add__(self, other):
        return self.graph.add_op(self, other)

    def __sub__(self, other):
        return self.graph.sub(self, other)

    def __mul__(self, other):
        return self.graph.mul(self, other)

    def __matmul__(self, other):
        return self.graph.matmul(self, other)

    def __repr__(self):
        return f"Node(%{self.id}, {self.op})"


class Graph:
    """Owns nodes and provides builder methods."""

    def __init__(self):
        self.nodes = []

    # ---------- core ----------
    def _make(self, op, inputs=(), value=None, name=None, attrs=None):
        node = Node(self, len(self.nodes), op, inputs, value, name, attrs)
        self.nodes.append(node)
        return node

    def _wrap(self, x):
        return x if isinstance(x, Node) else self.const(x)

    # ---------- builders ----------
    def input(self, name):
        return self._make("input", name=name)

    def const(self, value):
        return self._make("const", value=np.asarray(value, dtype=np.float64))

    def matmul(self, a, b):
        return self._make("matmul", [self._wrap(a), self._wrap(b)])

    def add_op(self, a, b):
        return self._make("add", [self._wrap(a), self._wrap(b)])

    def sub(self, a, b):
        return self._make("sub", [self._wrap(a), self._wrap(b)])

    def mul(self, a, b):
        return self._make("mul", [self._wrap(a), self._wrap(b)])

    def relu(self, a):
        return self._make("relu", [a])

    def transpose(self, a):
        return self._make("transpose", [a])

    def sum(self, a, axis=None, keepdims=False):
        return self._make("sum", [a], attrs={"axis": axis, "keepdims": keepdims})

    def softmax_xent(self, logits, labels):
        """Mean softmax cross-entropy. labels are one-hot."""
        return self._make("softmax_xent", [logits, self._wrap(labels)])

    # helper ops used by autodiff / passes
    def relu_grad(self, x):
        return self._make("relu_grad", [x])

    def sum_to_like(self, g, ref):
        """Sum g over broadcast axes so its shape equals ref's shape."""
        return self._make("sum_to_like", [g, ref])

    def softmax_xent_grad(self, logits, labels):
        return self._make("softmax_xent_grad", [logits, labels])

    def fused_linear_relu(self, x, w, b):
        return self._make("fused_linear_relu", [x, w, b])

    # ---------- traversal ----------
    def topo_order(self, outputs):
        """Nodes reachable from outputs, inputs-before-users."""
        if isinstance(outputs, Node):
            outputs = [outputs]
        visited, order = set(), []

        def visit(n):
            if n.id in visited:
                return
            visited.add(n.id)
            for i in n.inputs:
                visit(i)
            order.append(n)

        for o in outputs:
            visit(o)
        return order

    def dump(self, outputs, title="Graph"):
        """Print the IR in a readable form."""
        print(f"--- {title} ---")
        for n in self.topo_order(outputs):
            if n.op == "input":
                print(f"%{n.id} = input(\"{n.name}\")")
            elif n.op == "const":
                print(f"%{n.id} = const(shape={n.value.shape})")
            else:
                args = ", ".join(f"%{i.id}" for i in n.inputs)
                extra = f"  {n.attrs}" if n.attrs else ""
                print(f"%{n.id} = {n.op}({args}){extra}")
        print()


# ---------- reference interpreter (NumPy) ----------
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sum_to_like(g, ref):
    while g.ndim > ref.ndim:
        g = g.sum(axis=0)
    for ax, size in enumerate(ref.shape):
        if size == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


OPS = {
    "matmul": lambda x, a: x[0] @ x[1],
    "add": lambda x, a: x[0] + x[1],
    "sub": lambda x, a: x[0] - x[1],
    "mul": lambda x, a: x[0] * x[1],
    "relu": lambda x, a: np.maximum(x[0], 0.0),
    "relu_grad": lambda x, a: (x[0] > 0).astype(x[0].dtype),
    "transpose": lambda x, a: x[0].T,
    "sum": lambda x, a: np.sum(x[0], axis=a["axis"], keepdims=a["keepdims"]),
    "sum_to_like": lambda x, a: _sum_to_like(x[0], x[1]),
    "softmax_xent": lambda x, a: np.array(
        -np.sum(x[1] * np.log(_softmax(x[0]) + 1e-12)) / x[0].shape[0]
    ),
    "softmax_xent_grad": lambda x, a: (_softmax(x[0]) - x[1]) / x[0].shape[0],
    "fused_linear_relu": lambda x, a: np.maximum(x[0] @ x[1] + x[2], 0.0),
}


def evaluate(graph, outputs, feed=None):
    """Run the graph. Returns a list of arrays, one per output node."""
    feed = feed or {}
    single = isinstance(outputs, Node)
    out_nodes = [outputs] if single else list(outputs)
    values = {}
    for n in graph.topo_order(out_nodes):
        if n.op == "input":
            values[n.id] = np.asarray(feed[n.name], dtype=np.float64)
        elif n.op == "const":
            values[n.id] = n.value
        else:
            values[n.id] = OPS[n.op]([values[i.id] for i in n.inputs], n.attrs)
    results = [values[o.id] for o in out_nodes]
    return results[0] if single else results