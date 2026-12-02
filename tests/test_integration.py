import json
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request as Call, urlopen

from seedround.http_api import Server
from tests.fixture import Base, DEGRADED, QUERY, REGISTRY


class TestEntryPoint(Base):
    def test_cli_demo_applies_correction_with_quarantine(self):
        output = subprocess.check_output([sys.executable,'-m','seedround','demo','--degraded'], text=True)
        result = json.loads(output)
        self.assertEqual(result['previous']['version'], 1)
        self.assertEqual(result['decision']['version'], 2)
        self.assertGreater(len(result['update']['rejected']), 0)
        self.assertNotIn('private', [item['key'] for item in result['decision']['items']])
        self.assertTrue(result['previous']['items'])

    def test_over_capacity_batch_is_eliminated_before_basket_ranking(self):
        self.desk.catalog.promote(REGISTRY)
        over = QUERY | {'facets': {'qty': '29'}, 'request_id': 'over-capacity'}
        outcome = self.desk.find(over)
        self.assertEqual(outcome['filtered'].get('GARDEN_GROUP_SHARE_LIMIT'), 1)
        self.assertNotIn('first', [item['key'] for item in outcome['items']])

    def test_repack_day_publishes_new_epoch_and_does_not_reuse_old_ranking(self):
        first_publish = self.desk.catalog.promote(REGISTRY)
        self.assertEqual(first_publish['epoch'], 1)
        before = self.desk.find(QUERY)
        # A same-condition retry inside the active epoch replays the stored decision.
        self.assertEqual(self.desk.find(QUERY), before)
        repacked = REGISTRY['records'][0] | {'revision': 2, 'packed_day_unused': True}
        repacked['attributes'] = dict(repacked['attributes'], packed_day=0)
        second = self.desk.catalog.promote(
            {'expected_epoch': 1, 'records': [repacked]})
        self.assertGreater(second['epoch'], 1)
        after = self.desk.find(QUERY)
        self.assertEqual(after['epoch'], second['epoch'])
        self.assertNotEqual(after['epoch'], before['epoch'])
        self.assertEqual([item['key'] for item in after['items']],
                         [item['key'] for item in before['items']])

    def test_http_same_state_then_reopen(self):
        with Server(('127.0.0.1', 0), self.home) as server:
            runner = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02})
            runner.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                def request(path, payload=None):
                    body = json.dumps(payload).encode() if payload is not None else None
                    req = Call(base+path, data=body, headers={'Content-Type':'application/json'})
                    with urlopen(req, timeout=3) as res:
                        self.assertEqual(res.status, 200)
                        return json.load(res)

                self.assertIn('/recommend-seed', request('/routes')['POST'])
                self.assertEqual(request('/healthz')['epoch'], 0)
                one = request('/releases', REGISTRY)
                first = request('/recommend-seed', QUERY)
                self.assertEqual((one['version'], first['version']), (1,1))
                self.assertTrue(first['items'])
                self.assertEqual(request('/recommend-seed', QUERY), first)
                two = request('/releases', DEGRADED)
                self.assertEqual(len(two['rejected']), 1)
                with self.assertRaises(HTTPError) as error:
                    request('/releases', DEGRADED)
                self.assertEqual(error.exception.code, 409)
                error.exception.close()
                self.assertEqual(request('/activity')['generation']['version'], 2)
            finally:
                server.shutdown()
                runner.join(timeout=3)
        self.assertEqual(self.restart().status()['version'], 2)
