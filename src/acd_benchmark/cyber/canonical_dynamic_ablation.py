"""Evaluation-only interventions on the benchmark's complete dynamic feature block."""

from __future__ import annotations

import numpy as np

from acd_benchmark.cyber.dynamic_host_observation_mask import FixedBudgetDynamicHostMask
from acd_benchmark.cyber.observation_schema import (
    MAX_LOCAL_HOSTS, NODE_FEATURES, NUM_NODES, NUM_SUBNET_NODES,
)

DYNAMIC_ABLATIONS = ("identity", "zero_dynamic", "shuffle_dynamic")


class CanonicalDynamicAblation(FixedBudgetDynamicHostMask):
    """Transform canonical output after memory updates, never simulator state.

    Shuffle uses a fixed within-subnet derangement per agent/episode. Singleton
    strata cannot move. All dynamic columns move together, including validity,
    age, Analyse and decoy fields. Static features and relation blocks stay put.
    """

    def __init__(self, env, *, transform="identity", intervention_seed=73_000):
        if transform not in DYNAMIC_ABLATIONS:
            raise ValueError(f"Unknown dynamic ablation: {transform}")
        super().__init__(env, retention=1.0, mask_seed=intervention_seed,
                         mask_process="persistent")
        self.transform = transform
        self.process_name = transform
        self._permutations = {}
        self.last_intervention_audit = {}

    def reset(self, seed=None):
        self._permutations = {}
        self.last_intervention_audit = {}
        return super().reset(seed=seed)

    def _mask_observation(self, observation, *, agent_index):
        transformed, visible, count = super()._mask_observation(
            observation, agent_index=agent_index,
        )
        node_size = NUM_NODES * len(NODE_FEATURES)
        nodes = transformed[:node_size].reshape(NUM_NODES, len(NODE_FEATURES))
        hosts = np.flatnonzero(visible)
        sources = hosts.copy()
        if self.transform == "zero_dynamic":
            nodes[np.ix_(hosts, self._dynamic_indices)] = 0.0
        elif self.transform == "shuffle_dynamic":
            if agent_index not in self._permutations:
                membership = transformed[node_size:node_size + MAX_LOCAL_HOSTS * NUM_SUBNET_NODES].reshape(
                    MAX_LOCAL_HOSTS, NUM_SUBNET_NODES,
                )
                strata = {}
                for position, host in enumerate(hosts):
                    columns = np.flatnonzero(membership[host - NUM_SUBNET_NODES] > .5)
                    if len(columns) > 1:
                        raise ValueError("A host cannot belong to several shuffle strata")
                    strata.setdefault(int(columns[0]) if len(columns) else -1, []).append(position)
                rng = self._rng(agent_index)
                for positions in strata.values():
                    positions = np.asarray(positions, dtype=np.int64)
                    if len(positions) < 2:
                        continue
                    permuted = rng.permutation(positions)
                    while np.any(permuted == positions):
                        permuted = rng.permutation(positions)
                    sources[positions] = hosts[permuted]
                self._permutations[agent_index] = sources.copy()
            sources = self._permutations[agent_index]
            original = nodes[:, self._dynamic_indices].copy()
            nodes[np.ix_(hosts, self._dynamic_indices)] = original[sources]
        self.last_intervention_audit[str(agent_index)] = {
            "existing_host_count": count,
            "moved_host_count": int(np.count_nonzero(hosts != sources)),
            "destination_host_nodes": hosts.tolist(),
            "source_host_nodes": sources.tolist(),
        }
        return transformed, visible, count
