from dataclasses import replace

from seedround.sowing_proximity.contracts import Cohort
from seedround.variety_basket.service import choose_with_metrics
from seedround.variety_basket.mix import Diversity, binding_deadline, preferred, similarity
from seedround.model import Candidate, Request, record
from tests.fixture import Base, QUERY, SAMPLE


class TestSelection(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.snapshot = self.desk.catalog.read()
        self.request = Request.parse(QUERY)
        row = record(SAMPLE)
        self.hit = Candidate(row['key'], row, 1.0, ({'type':'passage','begin':0,'end':len(row['body']),'match':1.0},))

    def select(self, hits, request=None, state=None):
        return choose_with_metrics(state or self.snapshot, request or self.request, Cohort(), hits)

    def test_empty_pool_has_zero_coverage_without_division(self):
        result = self.select([])
        self.assertEqual(result['status'], 'no_match')
        self.assertIsNone(result['selection_metrics']['mean_score'])
        self.assertEqual(result['selection_metrics']['eligible'], 0)

    def test_zero_feature_never_escapes_selection(self):
        response = self.select([replace(self.hit, signal=0.0)])
        self.assertEqual(response['items'], [])
        self.assertEqual(response['below_floor'], 1)

    def test_selection_reports_actual_rows(self):
        out = self.select([self.hit])
        self.assertEqual([item['key'] for item in out['items']], ['first'])
        self.assertEqual(out['selection_metrics']['shown'], 1)
        self.assertEqual(out['selection_metrics']['mean_score'], 1.0)

    def test_selected_rows_do_not_expose_private_attributes(self):
        row = self.hit.row | {'attributes': {'internal_reference':'HIDDEN_TOKEN', 'entity':'xyz'}}
        clean = self.select([replace(self.hit, row=row)])
        self.assertNotIn('HIDDEN_TOKEN', repr(clean))
        self.assertNotIn('attributes', clean['items'][0])

    def test_group_cap_and_clock_preserve_coverage(self):
        other = replace(self.hit,key='other',row=self.hit.row | {'group':'alt'},relevance=.72)
        duplicate = replace(self.hit,key='sibling',relevance=.95)
        result = self.select([other,duplicate,self.hit])
        self.assertEqual({x['key'] for x in result['items']},{'first','other'})
        self.assertEqual(result['group_counts'], {self.hit.row['group']:1,'alt':1})

    def test_temporal_bonus_max_is_bounded(self):
        rule = Diversity(1, .22, .2, 100, {})
        near = replace(self.hit, row=self.hit.row | {'ends':12001})
        far = replace(self.hit, row=self.hit.row | {'ends':15000})
        self.assertAlmostEqual(preferred(near,[],12000,rule) - preferred(far,[],12000,rule),.198)

    def test_tightest_of_validity_retest_and_sowing_sets_order(self):
        loose = replace(self.hit, key='loose',
                        row=self.hit.row | {'ends': 20000, 'attributes': {'retest_due': 19000, 'sow_by': 18000}})
        tight = replace(self.hit, key='tight',
                        row=self.hit.row | {'ends': 20000, 'attributes': {'retest_due': 12500, 'sow_by': 13000}})
        self.assertEqual(binding_deadline(loose.row, 12000)[1], 'sowing')
        self.assertEqual(binding_deadline(tight.row, 12000)[1], 'retest')
        policy = self.snapshot.policy | {'selection': self.snapshot.policy['selection'] | {'group_cap': 2}}
        result = self.select([loose, tight], state=replace(self.snapshot, policy=policy))
        self.assertEqual([item['key'] for item in result['items']], ['tight', 'loose'])
        first = result['items'][0]
        self.assertEqual(first['binding_deadline_at'], 12500)
        self.assertEqual(first['binding_deadline_source'], 'retest')
        self.assertEqual(first['remaining_seconds'], 500)

    def test_scene_tag_does_not_count_as_same_family_redundancy(self):
        scene = {'教学场景', '菜园'}
        left = {'tags': ['豆科', '教学场景', '菜园']}
        right = {'tags': ['茄科', '教学场景', '菜园']}
        # Without the scene vocabulary the shared labels inflate similarity.
        self.assertGreater(similarity(left, right), similarity(left, right, frozenset(scene)))
        self.assertEqual(similarity(left, right, frozenset(scene)), 0.0)
        # The request facet value is itself treated as a scene label.
        request = replace(self.request, facets={'class': '菜园'})
        a = replace(self.hit, key='a', row=self.hit.row | {'group': 'legume', 'tags': ['豆科', '菜园']})
        b = replace(self.hit, key='b', row=self.hit.row | {'group': 'solanum', 'tags': ['茄科', '菜园']})
        policy = self.snapshot.policy | {'selection': self.snapshot.policy['selection'] | {'group_cap': 2}}
        state = replace(self.snapshot, policy=policy)
        out = self.select([a, b], request=request, state=state)
        self.assertEqual({x['key'] for x in out['items']}, {'a', 'b'})
        self.assertEqual(out['items'][0]['similarity_to_shown'], 0.0)

    def _reserve_candidates(self):
        verified = replace(
            self.hit, key='grounded', relevance=.80,
            row=self.hit.row | {'group': 'brassica'},
            evidence=({'type': 'operator_check', 'sowing': 'steady_soil'},))
        unverified = replace(
            self.hit, key='unverified', relevance=.95,
            row=self.hit.row | {'group': 'brassica'},
            evidence=({'type': 'operator_check', 'sowing': 'unverified_soil'},))
        outsider = replace(self.hit, key='outsider', relevance=.99,
                           row=self.hit.row | {'group': 'leafy'})
        return verified, unverified, outsider

    def test_reserved_seat_prefers_soil_verified_lot(self):
        verified, unverified, outsider = self._reserve_candidates()
        policy = self.snapshot.policy | {'selection': self.snapshot.policy['selection'] | {'group_cap': 2}}
        result = self.select([outsider, unverified, verified], state=replace(self.snapshot, policy=policy))
        # The brassica reserve must be filled by the soil-verified lot first even
        # though the unverified lot carries the higher raw score.
        self.assertEqual(result['items'][0]['key'], 'grounded')
        self.assertIn('brassica', result['group_counts'])

    def test_unverified_lot_kept_as_fallback_for_family_coverage(self):
        verified, unverified, _ = self._reserve_candidates()
        # No verified brassica candidate exists, so the family is still represented.
        result = self.select([unverified])
        self.assertEqual([item['key'] for item in result['items']], ['unverified'])
        self.assertEqual(result['unfilled_reserves'], {})

    def test_dropping_reserved_family_retires_old_seat_immediately(self):
        _, unverified, outsider = self._reserve_candidates()
        without_reserve = self.snapshot.policy | {
            'selection': {key: value for key, value in self.snapshot.policy['selection'].items()
                          if key != 'reserves'}}
        state = replace(self.snapshot, policy=without_reserve)
        result = self.select([outsider, unverified], state=state)
        self.assertEqual(result['unfilled_reserves'], {})
        # No reserve is configured on this generation, so no gap can remain.
        self.assertEqual(result['coverage']['groups']['brassica']['reserve'], 0)
        self.assertEqual(result['coverage']['groups']['brassica']['reserve_gap'], 0)
