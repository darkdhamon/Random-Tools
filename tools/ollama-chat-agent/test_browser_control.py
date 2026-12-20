import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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

    def test_types_with_discovered_element_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            browser = ChromeController(Path(temp))
            browser._driver = MagicMock()
            browser._element_refs["@e3"] = (
                [], 2, '{"label":"Username","name":"","tag":"input","text":"","type":"text"}', 0,
            )
            browser._driver.execute_script.return_value = True

            with patch.object(browser, "_type_focused") as type_focused:
                result = browser.type_text("@e3", "hello")

            browser._driver.execute_script.assert_called_once()
            type_focused.assert_called_once_with(browser._driver, "hello", True)
            self.assertIn("@e3", result)

    def test_expired_element_reference_requires_rediscovery(self):
        with tempfile.TemporaryDirectory() as temp:
            browser = ChromeController(Path(temp))
            browser._driver = MagicMock()
            with self.assertRaisesRegex(ValueError, "chrome_interactive_elements"):
                browser.click("@e99")

    def test_rejects_typing_into_a_button_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            browser = ChromeController(Path(temp))
            browser._driver = MagicMock()
            browser._element_refs["@e4"] = (
                [], 3, '{"label":"Send","name":"","tag":"button","text":"Send","type":"button"}', 0,
            )
            with self.assertRaisesRegex(ValueError, "not a text-entry field"):
                browser.type_text("@e4", "send")


if __name__ == "__main__":
    unittest.main()
