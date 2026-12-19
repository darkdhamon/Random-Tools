"""Opt-in live Chrome test: OLLAMA_AGENT_LIVE_BROWSER=1 python -m unittest -v."""

import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from browser_control import ChromeController


class _Page(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"""<!doctype html><title>Agent Browser Test</title>
        <input id='query'><button id='apply' onclick='document.querySelector("#result").textContent=document.querySelector("#query").value'>Apply</button>
        <p id='result'>Waiting</p>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        pass


@unittest.skipUnless(os.getenv("OLLAMA_AGENT_LIVE_BROWSER") == "1", "live Chrome test is opt-in")
class LiveChromeTests(unittest.TestCase):
    def test_navigation_typing_and_clicking(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Page)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                browser = ChromeController(Path(temp), headless=True)
                try:
                    page = browser.open_url(f"http://127.0.0.1:{server.server_port}/")
                    self.assertIn("Agent Browser Test", page)
                    elements = browser.interactive_elements()
                    self.assertIn("#query", elements)
                    self.assertIn("#apply", elements)
                    browser.type_text("#query", "Chrome tool verified")
                    page = browser.click("#apply")
                    self.assertIn("Chrome tool verified", page)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
