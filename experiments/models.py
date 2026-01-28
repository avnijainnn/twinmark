# experiments/models.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GNN_Teacher(torch.nn.Module):
    def __init__(self, in_dim, hidden=64, out_dim=1, num_layers=2):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_dim, hidden))
        for _ in range(num_layers-2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, out_dim))
    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
        x = self.convs[-1](x, edge_index)
        return x.squeeze(-1)  # predicted next-belief scalar

# experiments/models.py (append)
class MLP_Student(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, out_dim=1):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden//2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden//2, out_dim)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)
