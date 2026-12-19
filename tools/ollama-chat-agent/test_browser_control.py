import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from browser_control import ChromeController


class ChromeControllerTests(unittest.TestCase):
    def test_browser_state_is_scoped_to_project(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp).resolve()
            browser = ChromeController(project)
            for path in (browser.profile_dir, browser.download_dir, browser.state_dir):
                path.resolve().relative_to(project)

    def test_rejects_non_web_urls(self):
        with tempfile.TemporaryDirectory() as temp:
            browser = ChromeController(Path(temp))
            with self.assertRaises(ValueError):
                browser.open_url("file:///private.txt")

    def test_types_with_css_selector(self):
        with tempfile.TemporaryDirectory() as temp:
            browser = ChromeController(Path(temp))
            browser._driver = MagicMock()
            element = browser._driver.find_element.return_value
            result = browser.type_text("#query", "hello")
            browser._driver.find_element.assert_called_once_with("css selector", "#query")
            element.clear.assert_called_once()
            self.assertEqual([call.args[0] for call in element.send_keys.call_args_list], list("hello"))
            self.assertIn("#query", result)


if __name__ == "__main__":
    unittest.main()
