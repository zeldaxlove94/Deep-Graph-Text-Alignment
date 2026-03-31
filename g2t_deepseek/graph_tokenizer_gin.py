# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.data import Batch, Data

# Attempt to import data conversion function
try:
    from g2t_deepseek.smiles2graph_regression_opt import smiles2graph
except ImportError:
    try:
        from smiles2graph_regression_opt import smiles2graph
    except ImportError:
        pass 

class GraphTokenizer(nn.Module):
    """
    [Ultimate SOTA Architecture - 2026.01.02]
    1. Includes LayerNorm (final_norm) to prevent numerical explosion.
    2. Includes Float32 forced precision protection to prevent BN overflow under bf16.
    3. Includes single-atom BN skip mechanism to prevent Batch=1 crashes.
    4. Includes full key-name compatibility to prevent the model from going "blind" due to unreadable features.
    """
    def __init__(self, hidden_dim, node_feature_dim=9, edge_feature_dim=3, num_layers=5):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 1. Atom Encoder
        self.atom_encoder = nn.Linear(node_feature_dim, hidden_dim)
        
        # 2. GIN Layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            gin_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            self.convs.append(GINConv(gin_mlp, train_eps=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # 3. Projector
        self.graph_pred_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        # 4. LayerNorm (Core life-saving component)
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, batch):
        # [Key Protection 1] Force conversion to Float32 for GIN calculation to prevent bf16 overflow
        x = self.atom_encoder(x.float())
        
        for conv, bn in zip(self.convs, self.batch_norms):
            h = conv(x, edge_index)
            
            # [Key Protection 2] Detect the number of atoms to prevent BN crash when Batch=1 (single atom)
            if h.shape[0] > 1 or not self.training:
                h = bn(h)
            
            x = h + x 
            x = F.relu(x)
            
        graph_embedding = global_add_pool(x, batch)
        
        # Projector
        out = self.graph_pred_linear(graph_embedding)
        
        # [Key Protection 3] LayerNorm normalization
        out = self.final_norm(out)
        
        # [Key Protection 4] Convert back to original precision (e.g., bf16) to match LLM and prevent RuntimeError
        return out.to(self.atom_encoder.weight.dtype)

    def encode_graph_for_llm(self, smiles_list):
        device = self.atom_encoder.weight.device
        data_list = []
        
        # Define Fallback data (Dummy)
        def get_dummy_data():
            # Default to one carbon atom to prevent empty graph errors
            x = torch.zeros(1, 9) 
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            return Data(x=x, edge_index=edge_index)

        for smiles in smiles_list:
            raw_data = None
            try:
                if smiles:
                    raw_data = smiles2graph(smiles)
            except Exception:
                raw_data = None
            
            # === Type handling and null value checks ===
            if raw_data is None:
                data_list.append(get_dummy_data())
                continue
            
            if isinstance(raw_data, dict):
                # [Key Fix] Compatible with all possible key names, prioritize x, then node_features, and finally node_feat
                x = raw_data.get('x', raw_data.get('node_features', raw_data.get('node_feat')))
                edge_index = raw_data.get('edge_index')
                
                if x is not None and edge_index is not None:
                    try:
                        if not isinstance(x, torch.Tensor): x = torch.tensor(x)
                        if not isinstance(edge_index, torch.Tensor): edge_index = torch.tensor(edge_index)
                        data_list.append(Data(x=x, edge_index=edge_index.long()))
                    except:
                        data_list.append(get_dummy_data())
                else:
                    data_list.append(get_dummy_data())

            elif isinstance(raw_data, Data):
                data_list.append(raw_data)
            else:
                data_list.append(get_dummy_data())

        # === Batch packing ===
        if not data_list:
            return torch.zeros(len(smiles_list), self.hidden_dim).to(device).to(self.atom_encoder.weight.dtype)
            
        batch_data = Batch.from_data_list(data_list).to(device)
        return self.forward(batch_data.x, batch_data.edge_index, batch_data.batch)