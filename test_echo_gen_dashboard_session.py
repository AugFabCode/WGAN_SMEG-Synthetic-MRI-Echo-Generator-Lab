"""Local HTTP regression checks for browser session renewal after a dashboard restart.

No TensorFlow, datasets, or worker processes are needed.
"""
import http.client
import json
from pathlib import Path
import re
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import echo_gen_dashboard as dashboard


class DashboardSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.actions = []
        self.stops = []
        self.server = None
        self.thread = None
        self.ready = threading.Event()
        self.real_http_server = dashboard.ThreadingHTTPServer
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]

        tests = self

        class FakeJobs:
            def __init__(self, project, preview_url):
                self.project = project

            def status(self, include_log=False):
                return {
                    'state': 'idle',
                    'project': str(self.project),
                    'run_instance': '',
                }

            def start(self, action, config):
                tests.actions.append((action, config))

            def stop(self):
                tests.stops.append(True)

        def capture_server(address, handler_class):
            server = self.real_http_server(address, handler_class)
            server.daemon_threads = True
            self.server = server
            self.ready.set()
            return server

        self.jobs_patch = patch.object(dashboard, 'Jobs', FakeJobs)
        self.server_patch = patch.object(
            dashboard, 'ThreadingHTTPServer', capture_server
        )
        self.jobs_patch.start()
        self.server_patch.start()
        self.addCleanup(self.jobs_patch.stop)
        self.addCleanup(self.server_patch.stop)
        self.addCleanup(self._stop_server)
        self._start_server()

    def _start_server(self):
        self.ready.clear()
        self.thread = threading.Thread(
            target=dashboard.serve, args=(self.project, self.port), daemon=True,
        )
        self.thread.start()
        self.assertTrue(self.ready.wait(5), 'Dashboard server failed to start')

    def _stop_server(self):
        if self.server is not None:
            self.server.shutdown()
            if self.thread is not None:
                self.thread.join(timeout=5)
                self.assertFalse(self.thread.is_alive())
            self.server = None
            self.thread = None

    def request(self, method, path, *, token=None, host=None, payload=None):
        headers = {}
        if host is not None:
            headers['Host'] = host
        if token is not None:
            headers['X-Echo-Token'] = token
        data = None
        if payload is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(payload)
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        try:
            conn.request(method, path, body=data, headers=headers)
            response = conn.getresponse()
            raw = response.read().decode('utf-8')
            parsed = raw if path == '/' else json.loads(raw)
            return response.status, parsed, dict(response.getheaders())
        finally:
            conn.close()

    def test_session_endpoint_is_same_host_only_and_not_cached(self):
        status, html, headers = self.request('GET', '/')
        self.assertEqual(status, 200)
        page_token = re.search(r"let token='([^']+)'", html)
        self.assertIsNotNone(page_token)
        status, data, headers = self.request('GET', '/api/session')
        self.assertEqual(status, 200)
        self.assertEqual(data['token'], page_token.group(1))
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertEqual(headers['X-Frame-Options'], 'DENY')
        self.assertNotIn('Access-Control-Allow-Origin', headers)

        denied, body, _ = self.request(
            'GET', '/api/session', host='external.example:8765'
        )
        self.assertEqual(denied, 403)
        self.assertEqual(body['code'], 'invalid_host')
        self.assertNotIn('token', body)

    def test_old_token_rejected_after_restart_and_new_token_works_once(self):
        _, old, _ = self.request('GET', '/api/session')
        old_token = old['token']
        self._stop_server()
        self._start_server()
        _, new, _ = self.request('GET', '/api/session')
        new_token = new['token']
        self.assertNotEqual(old_token, new_token)
        payload = {
            'action': 'prepare',
            'config': {
                'CHUNK_GRID': [6, 6, 4],
                'MIN_BRAIN_FRACTION_PER_CHUNK': 0.50,
                'OVERWRITE_PREPROCESSING': True,
                'OVERWRITE_DERIVED': True,
            },
        }
        status, body, _ = self.request(
            'POST', '/api/start', token=old_token, payload=payload
        )
        self.assertEqual(status, 403)
        self.assertEqual(body['code'], 'session_expired')
        self.assertEqual(len(self.actions), 0)

        status, body, _ = self.request(
            'POST', '/api/start', token=new_token, payload=payload
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.actions, [('prepare', payload['config'])])

    def test_invalid_host_is_not_treated_as_session_expiry(self):
        _, session, _ = self.request('GET', '/api/session')
        status, body, _ = self.request(
            'POST', '/api/start', token=session['token'],
            host='external.example:8765',
            payload={'action': 'prepare', 'config': {}},
        )
        self.assertEqual(status, 403)
        self.assertEqual(body['code'], 'invalid_host')
        self.assertEqual(self.actions, [])

    def test_stop_uses_same_new_token_authorization(self):
        _, session, _ = self.request('GET', '/api/session')
        status, body, _ = self.request('POST', '/api/stop', token='old-token')
        self.assertEqual(status, 403)
        self.assertEqual(body['code'], 'session_expired')
        self.assertEqual(self.stops, [])
        status, _, _ = self.request(
            'POST', '/api/stop', token=session['token']
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.stops, [True])


if __name__ == '__main__':
    unittest.main()
