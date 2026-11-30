from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from acd_benchmark.cyber.canonical_dynamic_ablation import CanonicalDynamicAblation
from acd_benchmark.cyber.dynamic_host_observation_mask import (
    DYNAMIC_NODE_FEATURES, FixedBudgetDynamicHostMask, STATIC_NODE_FEATURES,
)
from acd_benchmark.cyber.observation_schema import (
    CanonicalObservation, FEATURE_INDEX, GLOBAL_FEATURES, MAX_LOCAL_HOSTS,
    NODE_FEATURES, NUM_NODES, NUM_SUBNET_NODES, flat_observation_dim,
)
from acd_benchmark.rl.policies.encoder_ablation import encoder_propagation
from acd_benchmark.rl.policies.factory import build_policy
from scripts.evaluation.run_canonical_ablations import (
    VARIANTS, build_jobs, episode_path, summarize, valid_episode,
)


def observation(offset=0):
    nodes = np.zeros((NUM_NODES, len(NODE_FEATURES)), np.float32)
    membership = np.zeros((MAX_LOCAL_HOSTS, NUM_SUBNET_NODES), np.float32)
    for subnet in range(3):
        nodes[subnet, FEATURE_INDEX['exists']] = 1
        nodes[subnet, FEATURE_INDEX['is_subnet']] = 1
        nodes[subnet, FEATURE_INDEX['controlled']] = 1
    for row, subnet in enumerate([0, 0, 0, 1, 1, 2]):
        host = NUM_SUBNET_NODES + row
        for feature in DYNAMIC_NODE_FEATURES:
            nodes[host, FEATURE_INDEX[feature]] = offset + row + .1 * FEATURE_INDEX[feature]
        nodes[host, FEATURE_INDEX['exists']] = 1
        nodes[host, FEATURE_INDEX['is_host']] = 1
        nodes[host, FEATURE_INDEX['is_user']] = row % 2
        membership[row, subnet] = 1
    return CanonicalObservation(
        node_features=nodes, host_membership=membership,
        structural_adjacency=np.ones((NUM_SUBNET_NODES, NUM_SUBNET_NODES), np.float32),
        communication_policy=np.eye(NUM_SUBNET_NODES, dtype=np.float32),
        firewall_blocks=np.zeros((NUM_SUBNET_NODES, NUM_SUBNET_NODES), np.float32),
        global_features=np.ones(len(GLOBAL_FEATURES), np.float32),
    ).flat_view()


class DummyEnv:
    possible_agents = ('blue_agent_0',)
    node_feature_names = NODE_FEATURES
    last_canonical = {}

    def __init__(self):
        self.tick = 0

    def output(self):
        return {'blue_agent_0': observation(self.tick)}, {
            'blue_agent_0': {'action_mask': np.array([True, False]), 'decision_ready': True},
        }

    def reset(self, seed=None):
        self.tick = 0
        return self.output()

    def step(self, actions):
        self.tick += 1
        obs, infos = self.output()
        return obs, {'blue_agent_0': -2.}, {'blue_agent_0': False}, {'blue_agent_0': False}, infos


def nodes(obs):
    return obs[:NUM_NODES * len(NODE_FEATURES)].reshape(NUM_NODES, len(NODE_FEATURES))


def test_identity_exact_and_global_rng_untouched():
    gate = CanonicalDynamicAblation(DummyEnv())
    np.random.seed(100)
    expected = np.random.random()
    np.random.seed(100)
    obs, _ = gate.reset(seed=900)
    assert np.random.random() == expected
    np.testing.assert_array_equal(obs['blue_agent_0'], observation())


def test_zero_matches_exact_main_mask_scope_and_preserves_underlying_memory():
    raw = DummyEnv()
    gate = CanonicalDynamicAblation(raw, transform='zero_dynamic')
    obs, infos = gate.reset(seed=900)
    original = observation()
    reference = FixedBudgetDynamicHostMask(DummyEnv(), retention=0, mask_process='persistent')
    expected, _ = reference.reset(seed=900)
    np.testing.assert_array_equal(obs['blue_agent_0'], expected['blue_agent_0'])
    static = [FEATURE_INDEX[n] for n in STATIC_NODE_FEATURES]
    np.testing.assert_array_equal(nodes(obs['blue_agent_0'])[:, static], nodes(original)[:, static])
    size = NUM_NODES * len(NODE_FEATURES)
    np.testing.assert_array_equal(obs['blue_agent_0'][size:], original[size:])
    np.testing.assert_array_equal(infos['blue_agent_0']['action_mask'], [True, False])
    updated, rewards, _, _, info = gate.step({})
    assert raw.tick == 1 and rewards['blue_agent_0'] == -2
    assert nodes(raw.output()[0]['blue_agent_0'])[NUM_SUBNET_NODES, FEATURE_INDEX['decoy_active']] > 0
    assert nodes(updated['blue_agent_0'])[NUM_SUBNET_NODES, FEATURE_INDEX['decoy_active']] == 0
    np.testing.assert_array_equal(info['blue_agent_0']['action_mask'], [True, False])


def test_shuffle_fixed_subnet_derangement_and_whole_dynamic_bundles():
    gate = CanonicalDynamicAblation(DummyEnv(), transform='shuffle_dynamic')
    obs, _ = gate.reset(seed=900)
    audit = deepcopy(gate.last_intervention_audit['0'])
    assert audit['moved_host_count'] == 5
    dest, source = audit['destination_host_nodes'], audit['source_host_nodes']
    assert source[-1] == dest[-1]  # Singleton stratum.
    assert set(source[:3]) == set(dest[:3]) and set(source[3:5]) == set(dest[3:5])
    indices = [FEATURE_INDEX[n] for n in DYNAMIC_NODE_FEATURES]
    np.testing.assert_array_equal(nodes(obs['blue_agent_0'])[np.ix_(dest, indices)], nodes(observation())[np.ix_(source, indices)])
    newer, _, _, _, _ = gate.step({})
    assert gate.last_intervention_audit['0'] == audit
    np.testing.assert_array_equal(nodes(newer['blue_agent_0'])[np.ix_(dest, indices)], nodes(observation(1))[np.ix_(source, indices)])
    other = CanonicalDynamicAblation(DummyEnv(), transform='shuffle_dynamic')
    again, _ = other.reset(seed=900)
    np.testing.assert_array_equal(again['blue_agent_0'], obs['blue_agent_0'])


def config(encoder):
    return dict(policy_type='structured_' + encoder, num_actions=242,
                observation_dim=flat_observation_dim(), node_embedding_dim=8,
                context_dim=8, head_hidden_dim=16, canonical_schema='v2',
                node_hidden_dim=8, gcn_hidden_dim=8, gcn_layers=2,
                sage_hidden_dim=8, sage_layers=2, gin_hidden_dim=8, gin_layers=2,
                gat_hidden_dim=8, gat_layers=2, gat_heads=2)


@pytest.mark.parametrize('encoder', ['nodemlp', 'gcn', 'graphsage', 'gin', 'gat'])
def test_encoder_control_preserves_heads_weights_input_and_restores(encoder):
    torch.set_num_threads(1)
    torch.manual_seed(900)
    policy = build_policy(config(encoder)).eval()
    obs = torch.from_numpy(observation()).unsqueeze(0)
    before_obs = obs.clone()
    before_weights = {k: v.clone() for k, v in policy.state_dict().items()}
    original = policy._edge_action_features
    captured = []
    def capture(n, embeddings, context, structural, communication, firewall):
        captured.append(tuple(x.clone() for x in (structural, communication, firewall)))
        return original(n, embeddings, context, structural, communication, firewall)
    policy._edge_action_features = capture
    with torch.no_grad():
        baseline = policy(obs)
        with encoder_propagation(policy, no_neighbors=True):
            altered = policy(obs)
        restored = policy(obs)
    for a, b in zip(baseline, restored):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if encoder == 'nodemlp':
        for a, b in zip(baseline, altered):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        assert not torch.equal(baseline[0], altered[0])
    for first, second in zip(captured[0], captured[1]):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(obs, before_obs, rtol=0, atol=0)
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, before_weights[name], rtol=0, atol=0)


def test_control_restores_after_exception():
    policy = build_policy(config('gcn'))
    assert 'encode_nodes' not in policy.__dict__
    with pytest.raises(RuntimeError):
        with encoder_propagation(policy, no_neighbors=True):
            raise RuntimeError('test')
    assert 'encode_nodes' not in policy.__dict__


def test_formal_grid_and_fresh_seed_protocol(tmp_path):
    jobs = build_jobs(tmp_path, ['nodemlp', 'gcn', 'graphsage', 'gin', 'gat'],
                      ['full', 'mixed-q'], list(range(42, 47)))
    assert len(jobs) == 280 and len(jobs) * 30 == 8400
    assert len({j['id'] for j in jobs}) == 280
    assert set(j['variant'] for j in jobs) == set(VARIANTS)
    assert sum(j['variant'] == 'A0_identity' for j in jobs) == 100
    assert sum(j['variant'] == 'A3_no_neighbors' for j in jobs) == 80
    assert all(j['q'] == 1 for j in jobs if j['variant'] in ('A1_zero_dynamic', 'A2_shuffle_dynamic'))


def test_resume_rejects_wrong_checkpoint_and_partial_episode(tmp_path):
    job = dict(id='gcn/full/seed_42/A0_identity/q_1', checkpoint_sha256='abc')
    manifest = {'evaluation_source_sha256': 'code', 'protocol': {'environment_seed': 70000, 'action_seed': 71000}}
    path = episode_path(tmp_path, job, 0)
    assert not valid_episode(tmp_path, job, 0, manifest)
    path.parent.mkdir(parents=True)
    record = dict(job_id=job['id'], episode_index=0, checkpoint_sha256='abc',
                  evaluation_source_sha256='code', environment_seed=70000,
                  action_seed=71000, result={'episode_lengths': [499]})
    path.write_text(json.dumps(record))
    assert valid_episode(tmp_path, job, 0, manifest)
    record['checkpoint_sha256'] = 'wrong'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        valid_episode(tmp_path, job, 0, manifest)
    record['checkpoint_sha256'] = 'abc'
    record['result']['episode_lengths'] = [10]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        valid_episode(tmp_path, job, 0, manifest)


def test_paired_summary_counts_training_seeds_and_marks_partial(tmp_path):
    jobs = build_jobs(tmp_path / 'source', ['gcn'], ['full'], [42, 43],
                      variants=['A0_identity', 'A3_no_neighbors'])
    manifest = {'jobs': jobs, 'evaluation_source_sha256': 'code',
                'protocol': {'training_seeds': [42, 43]}}
    for job in jobs:
        if job['training_seed'] != 42:
            continue
        path = tmp_path / 'runs' / job['id'] / 'summary.json'
        path.parent.mkdir(parents=True)
        value = -100 if job['variant'] == 'A0_identity' else -150
        record = {'evaluation_source_sha256': 'code', 'evaluation_episodes': 30,
                  'metrics_summary': {name: {'mean': v} for name, v in {
                      'episode_return': value, 'availability': .8,
                      'compromise_burden': .2, 'ot_recovery_recall': None,
                  }.items()}}
        path.write_text(json.dumps(record))
    summarize(tmp_path, manifest)
    import csv
    with (tmp_path / 'paired_summary.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(r['training_seeds'] == '1' and r['complete_seed_grid'] == 'False' for r in rows)
    assert all(float(r['delta_episode_return_mean']) == -50 for r in rows)
    assert all(r['delta_episode_return_std'] == '' for r in rows)
    assert all(r['delta_ot_recovery_recall_missing'] == '1' for r in rows)
