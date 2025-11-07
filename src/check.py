import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import dgl

print("Torch device:", torch.device('cpu'))
print("CUDA available?", torch.cuda.is_available())

g = dgl.graph(([0, 1], [1, 2]))
g = g.to('cpu')
print(g)
