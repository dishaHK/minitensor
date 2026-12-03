"""Optimization passes: dead code elimination, constant folding, operator fusion."""
from .ir import Graph, Node, OPS


def _as_list(outputs):
    return [outputs] if isinstance(outputs, Node) else list(outputs)


def _copy(new, n, m):
    """Copy node n into graph `new`, wiring inputs through the id map m."""
    return new._make(n.op, [m[i.id] for i in n.inputs], n.value, n.name, dict(n.attrs))


def _use_counts(graph, outs):
    counts = {}
    for n in graph.topo_order(outs):
        for i in n.inputs:
            counts[i.id] = counts.get(i.id, 0) + 1
    for o in outs:
        counts[o.id] = counts.get(o.id, 0) + 1
    return counts


# ---------- Pass 1: dead code elimination ----------
def dce(graph, outputs):
    """Keep only nodes that the outputs depend on."""
    outs = _as_list(outputs)
    new, m = Graph(), {}
    for n in graph.topo_order(outs):   # topo_order only visits reachable nodes
        m[n.id] = _copy(new, n, m)
    return new, [m[o.id] for o in outs]


# ---------- Pass 2: constant folding ----------
def fold_constants(graph, outputs):
    """Evaluate any node whose inputs are all constants."""
    outs = _as_list(outputs)
    new, m = Graph(), {}
    for n in graph.topo_order(outs):
        if n.op not in ("input", "const") and n.inputs and all(m[i.id].op == "const" for i in n.inputs):
            val = OPS[n.op]([m[i.id].value for i in n.inputs], n.attrs)
            m[n.id] = new.const(val)
        else:
            m[n.id] = _copy(new, n, m)
    return dce(new, [m[o.id] for o in outs])   # clean up folded-away inputs


# ---------- Pass 3: operator fusion ----------
def fuse(graph, outputs):
    """relu(add(matmul(x, w), b)) -> fused_linear_relu(x, w, b).
    Only fuses when matmul and add are not used anywhere else."""
    outs = _as_list(outputs)
    uses = _use_counts(graph, outs)
    new, m = Graph(), {}
    for n in graph.topo_order(outs):
        fused = False
        if n.op == "relu":
            add = n.inputs[0]
            if add.op == "add" and uses[add.id] == 1:
                mm = add.inputs[0]
                if mm.op == "matmul" and uses[mm.id] == 1:
                    x, w = mm.inputs
                    b = add.inputs[1]
                    m[n.id] = new.fused_linear_relu(m[x.id], m[w.id], m[b.id])
                    fused = True
        if not fused:
            m[n.id] = _copy(new, n, m)
    return dce(new, [m[o.id] for o in outs])   # drops the now-dead matmul/add


# ---------- Pipeline ----------
def optimize(graph, outputs, verbose=False):
    outs = _as_list(outputs)
    if verbose:
        graph.dump(outs, "Original")
    g1, o1 = dce(graph, outs)
    g2, o2 = fold_constants(g1, o1)
    if verbose:
        g2.dump(o2, "After DCE + constant folding")
    g3, o3 = fuse(g2, o2)
    if verbose:
        g3.dump(o3, "After fusion")
    return g3, o3