import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Sequential, Linear, ReLU, LeakyReLU
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from typing import Tuple

class GraphProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.proj = Linear(input_dim, output_dim)
        self.conv = WeightedGNNLayer(node_dim=output_dim, edge_dim=1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return self.conv(x, edge_index, edge_attr)
    
class WeightedGNNLayer(MessagePassing):

    def __init__(self, node_dim: int, edge_dim: int):

        super().__init__(aggr='add') 
        self.msg_mlp = Sequential(Linear(node_dim, node_dim), ReLU())
        self.update_mlp = Sequential(Linear(node_dim + node_dim, node_dim), ReLU())

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:

        with torch.no_grad():
            sigma = 1.0
            weights = torch.exp(-torch.pow(edge_attr, 2) / (sigma ** 2)).squeeze(-1)

            attention_weights = softmax(weights, edge_index[1]) # edge_index[1]是目标节点索引

        return self.propagate(edge_index, x=x, attention_weights=attention_weights)

    def message(self, x_j: torch.Tensor, attention_weights: torch.Tensor) -> torch.Tensor:
        return attention_weights.unsqueeze(-1) * self.msg_mlp(x_j)

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.update_mlp(torch.cat([aggr_out, x], dim=-1))
    

class CoreGNNLayer(MessagePassing):

    def __init__(self, node_dim: int, edge_dim: int):
        super().__init__(aggr='mean')
        self.msg_mlp = Sequential(Linear(node_dim + edge_dim, node_dim), ReLU())
        self.update_mlp = Sequential(Linear(node_dim + node_dim, node_dim), ReLU())

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.msg_mlp(torch.cat([x_j, edge_attr], dim=-1))

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        new_emb = self.update_mlp(torch.cat([aggr_out, x], dim=-1))
        return F.normalize(new_emb, p=2, dim=-1)
        # return new_emb
    

class BipartiteGNN_Core(nn.Module):

    def __init__(self, node_dim: int, edge_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.edge_update_mlps = nn.ModuleList()
        self.bns = nn.ModuleList() 

        for _ in range(num_layers):
            self.convs.append(CoreGNNLayer(node_dim, edge_dim))
            self.edge_update_mlps.append(
                Sequential(Linear(node_dim + node_dim + edge_dim, edge_dim), ReLU())
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_layers):
            x_new = self.convs[i](x, edge_index, edge_attr)
            # x = self.bns[i](x_new) 
            x = x_new
            
            edge_source_emb = x[edge_index[0]]
            edge_target_emb = x[edge_index[1]]
            edge_attr_update = self.edge_update_mlps[i](
                torch.cat([edge_source_emb, edge_target_emb, edge_attr], dim=-1)
            )
            edge_attr = edge_attr_update
        return x

class ImputationDecoder(Module):
    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.net = Sequential(
            Linear(embed_dim * 2, hidden_dim),
            LeakyReLU(),
            Linear(hidden_dim, hidden_dim // 2),
            LeakyReLU(),
            Linear(hidden_dim // 2, 1)
        )

    def forward(self, h_sample: torch.Tensor, h_feature: torch.Tensor, impute_edge_index: torch.Tensor) -> torch.Tensor:

        sample_indices, feature_indices = impute_edge_index
        h_s_impute = h_sample[sample_indices]
        h_f_impute = h_feature[feature_indices]       

        h_concat = torch.cat([h_s_impute, h_f_impute], dim=1)
        
        return self.net(h_concat).squeeze()

class GACR(Module):
    def __init__(self, num_samples: int, num_features: int, 
                 s_input_dim: int, f_input_dim: int, 
                 embed_dim: int, edge_dim: int, num_gnn_layers: int,
                 decoder_hidden_dim: int,
                 projection_dim: int = 128): 
        super().__init__()
        self.num_samples = num_samples
        self.num_features = num_features

        self.sample_projector = GraphProjector(s_input_dim, embed_dim)
        self.feature_projector = Linear(f_input_dim, embed_dim)

        self.b_net_core = BipartiteGNN_Core(embed_dim, edge_dim, num_gnn_layers)

        self.edge_feat_proj = Linear(1, edge_dim)

        self.decoder = ImputationDecoder(embed_dim, decoder_hidden_dim)

        # 对比映射头
        self.projection_head = Sequential(
            Linear(embed_dim, projection_dim//2),
            ReLU(inplace=True),
            Linear(projection_dim//2, projection_dim)
        )

    def _prepare_graph_inputs(self, bipartite_edge_index, bipartite_edge_attr):
        edge_attr_unified = self.edge_feat_proj(bipartite_edge_attr)
        
        edge_index_unified = bipartite_edge_index.clone()
        edge_index_unified[1, :] += self.num_samples
        edge_index_rev = edge_index_unified.flip(0)
        
        edge_index_unified = torch.cat([edge_index_unified, edge_index_rev], dim=1)
        edge_attr_unified = torch.cat([edge_attr_unified, edge_attr_unified], dim=0)
        
        return edge_index_unified, edge_attr_unified

    def forward(self, 
                initial_sample_features: torch.Tensor,
                initial_feature_features: torch.Tensor,
                sample_graph: Tuple[torch.Tensor, torch.Tensor],
                bipartite_edge_index: torch.Tensor,
                bipartite_edge_attr: torch.Tensor,
                impute_edge_index: torch.Tensor) -> Tuple:

        h_s_initial = self.sample_projector(initial_sample_features, sample_graph[0], sample_graph[1])
        h_f_initial = self.feature_projector(initial_feature_features)

        x_unified = torch.cat([h_s_initial, h_f_initial], dim=0)
        
        edge_index_unified, edge_attr_unified = self._prepare_graph_inputs(bipartite_edge_index, bipartite_edge_attr)
        final_node_embeddings = self.b_net_core(x_unified, edge_index_unified, edge_attr_unified)
        proj_emb = self.projection_head(final_node_embeddings)

        h_s_final = final_node_embeddings[:self.num_samples]
        h_f_final = final_node_embeddings[self.num_samples:]

        predictions = self.decoder(h_s_final, h_f_final, impute_edge_index)
        
        return predictions, proj_emb