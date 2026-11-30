"""Temporary evaluation controls that leave raw relation inputs to heads intact."""

from contextlib import contextmanager

import torch


@contextmanager
def encoder_propagation(policy, *, no_neighbors=False):
    """Remove propagation edges only at encode_nodes, retaining self/root terms.

    GCN/GAT retain their layer-added self loops; SAGE retains root_weight;
    GIN retains its (1 + epsilon) root contribution. No weights are changed.
    NodeMLP is an exact negative control because it ignores these edge inputs.
    """
    if not no_neighbors:
        yield
        return
    original = policy.encode_nodes
    had_override = "encode_nodes" in policy.__dict__

    def without_neighbors(nodes, membership, structural):
        return original(nodes, torch.zeros_like(membership), torch.zeros_like(structural))

    policy.encode_nodes = without_neighbors
    try:
        yield
    finally:
        if had_override:
            policy.encode_nodes = original
        else:
            del policy.encode_nodes
