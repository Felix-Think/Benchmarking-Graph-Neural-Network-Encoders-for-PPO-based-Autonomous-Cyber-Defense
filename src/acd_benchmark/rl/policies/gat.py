import torch
from torch import nn
from torch_geometric.nn import GATConv

from acd_benchmark.cyber.observation_schema import NUM_NODES
from acd_benchmark.rl.policies.graph_edges import batched_edge_index
from acd_benchmark.rl.policies.structured_action import StructuredActionActorCritic


class StructuredGATActorCritic(StructuredActionActorCritic):
    """Multi-head GAT with a single-head output and unchanged policy heads."""

    def __init__(
        self,
        observation_dim,
        gat_hidden_dim=128,
        gat_layers=2,
        gat_heads=4,
        node_embedding_dim=64,
        context_dim=128,
        head_hidden_dim=128,
        canonical_schema="v2",
    ):
        super().__init__(
            observation_dim=observation_dim,
            node_embedding_dim=node_embedding_dim,
            context_dim=context_dim,
            head_hidden_dim=head_hidden_dim,
            canonical_schema=canonical_schema,
        )
        if gat_layers <= 0 or gat_heads <= 0 or gat_hidden_dim <= 0:
            raise ValueError("GAT layers, heads and hidden dimension must be positive")
        if gat_hidden_dim % gat_heads:
            raise ValueError(
                "gat_hidden_dim is the total width and must divide by gat_heads"
            )
        dimensions = [
            len(self.node_feature_names),
            *([gat_hidden_dim] * (gat_layers - 1)),
            node_embedding_dim,
        ]
        self.convolutions = nn.ModuleList(
            GATConv(
                source,
                target // gat_heads if index < gat_layers - 1 else target,
                heads=gat_heads if index < gat_layers - 1 else 1,
                concat=index < gat_layers - 1,
                dropout=0.0,
                add_self_loops=True,
            )
            for index, (source, target) in enumerate(
                zip(dimensions[:-1], dimensions[1:], strict=True)
            )
        )

    def encode_nodes(self, nodes, membership, structural):
        edge_index = batched_edge_index(membership, structural)
        embeddings = nodes.reshape(-1, len(self.node_feature_names))
        for convolution in self.convolutions:
            embeddings = torch.relu(convolution(embeddings, edge_index))
        return embeddings.reshape(nodes.shape[0], NUM_NODES, self.node_embedding_dim)
