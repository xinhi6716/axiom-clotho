import random
import unittest

from groupbench.group_time_lineage import (
    GroupTimeLineageError,
    audit_split_raw_ancestors as audit,
)


class CanonicalOriginTests(unittest.TestCase):
    def test_export_aliases_reveal_overlap_in_disjoint_declared_roots(self):
        nodes = [
            ('export_a', None), ('export_b', None), ('export_c', None), ('unused', None),
            ('upstream_a', ('export_a',)), ('fold_a', ('upstream_a', 'export_a')),
            ('fold_b', ('export_b',)), ('fold_c', ('export_c',)),
        ]
        assignments = [('a', 'fold_a', 'train'), ('b', 'fold_b', 'calibration'),
                       ('c', 'fold_c', 'evaluation')]
        aliases = [('export_a', 'frame'), ('export_b', 'frame'), ('export_c', 'frame'),
                   ('unused', 'unused_origin')]
        base = audit(nodes, row_assignments=assignments)
        self.assertEqual(base['raw_ancestors_used'], 3)
        self.assertFalse(any(base['raw_ancestors_shared'].values()))
        result = audit(nodes, row_assignments=assignments, raw_origin_aliases=aliases)
        canonical = result.pop('canonical_origin_audit')
        self.assertEqual(result, base)
        self.assertEqual(canonical, {
            'declared_raw_nodes': 4, 'declared_origins': 2, 'used': 1,
            'by_role': {'train': 1, 'calibration': 1, 'evaluation': 1},
            'shared': {'train_calibration': 1, 'train_evaluation': 1,
                       'calibration_evaluation': 1, 'all_three': 1},
        })
        self.assertNotIn('export_a', str(canonical))
        self.assertNotIn('frame', str(canonical))

    def test_roster_must_be_complete_and_assign_only_raw_nodes(self):
        nodes = [('a', None), ('b', None), ('unused', None), ('c', ('b',))]
        rows = [('1', 'a', 'train'), ('2', 'c', 'evaluation')]
        for invalid in (
            [('a', 'x'), ('b', 'y')],
            [('a', 'x'), ('b', 'y'), ('c', 'z')],
            [('a', 'x'), ('b', 'y'), ('b', 'z')],
            [('a', 'x'), ('b', 'y'), ('unused', ' bad')],
            [('a', 'x'), ('b', 'y'), ('unused', None)],
            [('a', 'x'), ('b', 'y'), ('unused', chr(0xD800))],
            iter([('a', 'x'), ('b', 'y'), ('unused', 'z')]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(GroupTimeLineageError):
                audit(nodes, row_assignments=rows, raw_origin_aliases=invalid)

    def test_exhaustive_set_oracle_on_random_dags_and_alias_groups(self):
        rng = random.Random(20261130)
        roles = ('train', 'calibration', 'evaluation')
        for _ in range(850):
            ids = [str(i) for i in range(rng.randint(4, 22))]
            graph, origins, ancestors = [], {}, {}
            for i, node in enumerate(ids):
                parents = (tuple(rng.sample(ids[:i], rng.randint(1, min(3, i))))
                           if i and rng.random() < 0.75 else None)
                graph.append((node, parents))
                if parents is None:
                    origins[node] = str(rng.randint(1, 5))
                    ancestors[node] = {origins[node]}
                else:
                    ancestors[node] = set().union(*(ancestors[p] for p in parents))
            rows, truth = [], {}
            for role in roles:
                chosen = rng.sample(ids, rng.randint(int(role != 'calibration'), 4))
                rows.extend((f'{role}-{n}', n, role) for n in chosen)
                truth[role] = set().union(*(ancestors[n] for n in chosen))
            aliases = list(origins.items())
            rng.shuffle(graph)
            rng.shuffle(rows)
            rng.shuffle(aliases)
            r = audit(graph, row_assignments=rows, raw_origin_aliases=aliases)['canonical_origin_audit']
            t, c, e = (truth[k] for k in roles)
            self.assertEqual(r['declared_origins'], len(set(origins.values())))
            self.assertEqual(r['used'], len(t | c | e))
            self.assertEqual(r['by_role'], {k: len(v) for k, v in truth.items()})
            self.assertEqual(r['shared'], {'train_calibration': len(t & c),
                                          'train_evaluation': len(t & e),
                                          'calibration_evaluation': len(c & e),
                                          'all_three': len(t & c & e)})
