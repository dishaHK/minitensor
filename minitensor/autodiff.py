"""Reverse-mode automatic differentiation that emits gradient nodes into the graph."""
from .ir import Node


def gradients(graph, loss, wrt):
    """
    Build gradient nodes of `loss` w.r.t. each node in `wrt`.
    Returns a list of Nodes (same order as `wrt`).
    The loss is treated as a scalar with upstream gradient 1.
    """
    grads = {}  # node id -> accumulated gradient Node

    def accumulate(node, g):
        if node.id in grads:
            grads[node.id] = graph.add_op(grads[node.id], g)
        else:
            grads[node.id] = g

    def unbroadcast(g, node):
        # if node was broadcast in forward (e.g. bias), sum gradient back to its shape
        return graph.sum_to_like(g, node)

    order = graph.topo_order(loss)

    # seed: d loss / d loss = 1
    grads[loss.id] = None  # placeholder, handled per op below

    for node in reversed(order):
        op = node.op
        ins = node.inputs

        # special case: the loss node itself
        if node is loss:
            if op == "softmax_xent":
                accumulate(ins[0], graph.softmax_xent_grad(ins[0], ins[1]))
            elif op == "sum":
                # d(sum)/d(x) = ones_like(x); we multiply by a ones const via broadcasting
                accumulate(ins[0], graph.mul(graph.const(1.0), _ones_like(graph, ins[0])))
            else:
                raise NotImplementedError(f"loss op {op} must be softmax_xent or sum")
            continue

        if node.id not in grads or grads[node.id] is None:
            continue  # node does not influence the loss
        g = grads[node.id]

        if op in ("input", "const"):
            continue
        elif op == "add":
            accumulate(ins[0], unbroadcast(g, ins[0]))
            accumulate(ins[1], unbroadcast(g, ins[1]))
        elif op == "sub":
            accumulate(ins[0], unbroadcast(g, ins[0]))
            accumulate(ins[1], unbroadcast(graph.mul(graph.const(-1.0), g), ins[1]))
        elif op == "mul":
            accumulate(ins[0], unbroadcast(graph.mul(g, ins[1]), ins[0]))
            accumulate(ins[1], unbroadcast(graph.mul(g, ins[0]), ins[1]))
        elif op == "matmul":
            a, b = ins
            accumulate(a, graph.matmul(g, graph.transpose(b)))   # dA = dC @ B^T
            accumulate(b, graph.matmul(graph.transpose(a), g))   # dB = A^T @ dC
        elif op == "relu":
            accumulate(ins[0], graph.mul(g, graph.relu_grad(ins[0])))
        elif op == "transpose":
            accumulate(ins[0], graph.transpose(g))
        elif op == "sum":
            raise NotImplementedError("sum is only supported as the loss op")
        else:
            raise NotImplementedError(f"no gradient rule for op '{op}'")

    out = []
    for w in wrt:
        if w.id not in grads or grads[w.id] is None:
            raise ValueError(f"{w} does not affect the loss")
        out.append(grads[w.id])
    return out


def _ones_like(graph, node):
    # multiplying by (node * 0 + 1) keeps shape without a new op type
    return graph.add_op(graph.mul(node, graph.const(0.0)), graph.const(1.0))