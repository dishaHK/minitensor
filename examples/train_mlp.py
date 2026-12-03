"""Train an MLP with MiniTensor's own autodiff, then run it three ways:
FP32 interpreter, compiled (fused graph + C++ kernels), and INT8 quantized."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from minitensor.ir import Graph, evaluate, OPS
from minitensor.autodiff import gradients
from minitensor.passes import optimize
from minitensor import backend
from minitensor.quant import quantize_symmetric, quantized_linear

np.random.seed(0)

# ---------- data ----------
digits = load_digits()
X = (digits.data / 16.0).astype(np.float64)          # pixels 0..16 -> 0..1
y = digits.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
Ytr = np.eye(10)[ytr]

# ---------- build the training graph ----------
g = Graph()
x, labels = g.input("x"), g.input("labels")
w1, b1, w2, b2 = (g.input(n) for n in ["w1", "b1", "w2", "b2"])
h = g.relu(x @ w1 + b1)
logits = h @ w2 + b2
loss = g.softmax_xent(logits, labels)
params = [w1, b1, w2, b2]
grad_nodes = gradients(g, loss, params)              # autodiff builds the backward graph

feed = {
    "w1": np.random.randn(64, 128) * np.sqrt(2 / 64),
    "b1": np.zeros(128),
    "w2": np.random.randn(128, 10) * np.sqrt(2 / 128),
    "b2": np.zeros(10),
}

# ---------- train with SGD ----------
lr, batch, epochs = 0.1, 64, 30
n = len(Xtr)
for epoch in range(1, epochs + 1):
    perm = np.random.permutation(n)
    for s in range(0, n, batch):
        idx = perm[s:s + batch]
        feed["x"], feed["labels"] = Xtr[idx], Ytr[idx]
        out = evaluate(g, [loss] + grad_nodes, feed)
        for p, grad in zip(params, out[1:]):
            feed[p.name] -= lr * grad                # SGD update
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:2d}  loss {float(out[0]):.4f}")

W1, B1, W2, B2 = (feed[k] for k in ("w1", "b1", "w2", "b2"))


# ---------- inference graph + compiled execution ----------
def accuracy(logits_arr):
    return float((np.argmax(logits_arr, axis=1) == yte).mean())


ig = Graph()
ix = ig.input("x")
iw1, ib1, iw2, ib2 = (ig.input(n) for n in ["w1", "b1", "w2", "b2"])
iout = ig.relu(ix @ iw1 + ib1) @ iw2 + ib2
opt_g, opt_out = optimize(ig, iout, verbose=True)    # prints IR before/after


def run_compiled(graph, out_node, feed_dict):
    """Execute the optimized graph; fused/matmul nodes dispatch to C++ kernels."""
    vals = {}
    for node in graph.topo_order([out_node]):
        if node.op == "input":
            vals[node.id] = np.asarray(feed_dict[node.name], dtype=np.float32)
        elif node.op == "const":
            vals[node.id] = node.value.astype(np.float32)
        elif node.op == "fused_linear_relu":
            a, b, c = (vals[i.id] for i in node.inputs)
            vals[node.id] = backend.fused_linear_relu(a, b, c)
        elif node.op == "matmul":
            a, b = (vals[i.id] for i in node.inputs)
            vals[node.id] = backend.matmul_tiled(a, b)
        else:
            vals[node.id] = OPS[node.op]([vals[i.id] for i in node.inputs], node.attrs)
    return vals[out_node.id]


test_feed = {"x": Xte, "w1": W1, "b1": B1, "w2": W2, "b2": B2}

# 1) FP32 reference (NumPy interpreter, float64)
acc_fp32 = accuracy(evaluate(ig, iout, test_feed))

# 2) Compiled: fused graph on C++ kernels (float32)
ops_used = [nd.op for nd in opt_g.topo_order(opt_out)]
acc_compiled = accuracy(run_compiled(opt_g, opt_out[0], test_feed))

# 3) INT8 quantized weights
q1, s1 = quantize_symmetric(W1)
q2, s2 = quantize_symmetric(W2)
hid = quantized_linear(Xte.astype(np.float32), q1, s1, B1.astype(np.float32), relu=True)
acc_int8 = accuracy(quantized_linear(hid, q2, s2, B2.astype(np.float32)))

fp32_bytes = (W1.size + W2.size) * 4
int8_bytes = (q1.size + q2.size) * 1

print("=" * 52)
print(f"Optimized graph ops : {ops_used}")
print(f"FP32 accuracy (interpreter)      : {acc_fp32 * 100:.2f}%")
print(f"FP32 accuracy (fused C++ kernels): {acc_compiled * 100:.2f}%")
print(f"INT8 accuracy (quantized)        : {acc_int8 * 100:.2f}%")
print(f"INT8 accuracy drop               : {(acc_fp32 - acc_int8) * 100:.2f} points")
print(f"Weight memory FP32 -> INT8       : {fp32_bytes} B -> {int8_bytes} B "
      f"({fp32_bytes / int8_bytes:.0f}x smaller)")