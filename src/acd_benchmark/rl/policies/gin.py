import torch
from torch import nn
from torch_geometric.nn import GINConv
from torch_geometric.utils import remove_self_loops

from acd_benchmark.cyber.observation_schema import NUM_NODES
from acd_benchmark.rl.policies.graph_edges import batched_edge_index
from acd_benchmark.rl.policies.structured_action import StructuredActionActorCritic


class StructuredGINActorCritic(StructuredActionActorCritic):
    """Sum-aggregation GIN, two-linear-layer MLPs and learned epsilon."""

    def __init__(
        self,
        observation_dim,
        gin_hidden_dim=64,
        gin_layers=2,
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
        if gin_layers <= 0 or gin_hidden_dim <= 0:
            raise ValueError("GIN layers and hidden dimension must be positive")
        dimensions = [
            len(self.node_feature_names),
            *([gin_hidden_dim] * (gin_layers - 1)),
            node_embedding_dim,
        ]
        self.convolutions = nn.ModuleList(
            GINConv(
                nn.Sequential(
                    nn.Linear(source, gin_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(gin_hidden_dim, target),
                ),
                train_eps=True,
            )
            for source, target in zip(dimensions[:-1], dimensions[1:], strict=True)
        )

    def encode_nodes(self, nodes, membership, structural):
        # GIN includes its own self term; do not count diagonal edges twice.
        edge_index, _ = remove_self_loops(batched_edge_index(membership, structural))
        embeddings = nodes.reshape(-1, len(self.node_feature_names))
        for convolution in self.convolutions:
            embeddings = torch.relu(convolution(embeddings, edge_index))
        return embeddings.reshape(nodes.shape[0], NUM_NODES, self.node_embedding_dim)
