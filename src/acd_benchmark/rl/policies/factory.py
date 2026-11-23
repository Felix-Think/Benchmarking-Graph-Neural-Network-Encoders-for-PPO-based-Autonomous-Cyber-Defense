"""Rebuild exactly the structured architecture recorded beside a checkpoint."""

from collections.abc import Mapping

from acd_benchmark.cyber.cc4_structured_action_env import NUM_STRUCTURED_ACTIONS
from acd_benchmark.rl.policies.gcn import StructuredGCNActorCritic
from acd_benchmark.rl.policies.graphsage import StructuredGraphSAGEActorCritic
from acd_benchmark.rl.policies.nodemlp import StructuredNodeMLPActorCritic
from acd_benchmark.rl.policies.gin import StructuredGINActorCritic
from acd_benchmark.rl.policies.gat import StructuredGATActorCritic


def build_policy(config: Mapping):
    if int(config["num_actions"]) != NUM_STRUCTURED_ACTIONS:
        raise ValueError("Expected the 242-action structured catalog")
    policy_type = config.get("policy_type")
    common = dict(
        observation_dim=int(config["observation_dim"]),
        node_embedding_dim=int(config["node_embedding_dim"]),
        context_dim=int(config["context_dim"]),
        head_hidden_dim=int(config["head_hidden_dim"]),
        canonical_schema=str(config["canonical_schema"]),
    )
    if policy_type == "structured_nodemlp":
        return StructuredNodeMLPActorCritic(
            **common, node_hidden_dim=int(config["node_hidden_dim"])
        )
    if policy_type == "structured_gcn":
        return StructuredGCNActorCritic(
            **common,
            gcn_hidden_dim=int(config["gcn_hidden_dim"]),
            gcn_layers=int(config["gcn_layers"]),
        )
    if policy_type == "structured_graphsage":
        return StructuredGraphSAGEActorCritic(
            **common,
            sage_hidden_dim=int(config["sage_hidden_dim"]),
            sage_layers=int(config["sage_layers"]),
        )
    if policy_type == "structured_gin":
        return StructuredGINActorCritic(
            **common, gin_hidden_dim=int(config.get("gin_hidden_dim", 64)),
            gin_layers=int(config.get("gin_layers", 2)),
        )
    if policy_type == "structured_gat":
        return StructuredGATActorCritic(
            **common, gat_hidden_dim=int(config.get("gat_hidden_dim", 128)),
            gat_layers=int(config.get("gat_layers", 2)),
            gat_heads=int(config.get("gat_heads", 4)),
        )
    raise ValueError(
        f"Unsupported policy {policy_type!r}; use the archive for legacy policies"
    )
