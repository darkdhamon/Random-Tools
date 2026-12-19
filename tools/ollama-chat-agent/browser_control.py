"""Small Selenium wrapper exposed to the local model as bounded Chrome tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse


class ChromeController:
    def __init__(
        self,
        project_dir: Path,
        settings_getter: Callable[[str], bool | int] | None = None,
        headless: bool = False,
    ):
        self.project_dir = project_dir.resolve()
        self.state_dir = self.project_dir / ".ollama-agent"
        self.profile_dir = self.state_dir / "chrome-profile"
        self.download_dir = self.project_dir / "downloads"
        self.headless = headless
        self.settings_getter = settings_getter or (lambda _key: 20_000)
        self._driver = None

    @property
    def driver(self):
        if self._driver is None:
            try:
                from selenium import webdriver
            except ImportError as exc:
                raise RuntimeError(
                    "Chrome control requires Selenium. Run: pip install -r requirements.txt"
                ) from exc
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            self.download_dir.mkdir(parents=True, exist_ok=True)
            selenium_cache = self.state_dir / "selenium-cache"
            selenium_cache.mkdir(parents=True, exist_ok=True)
            os.environ["SE_CACHE_PATH"] = str(selenium_cache)
            options = webdriver.ChromeOptions()
            options.add_argument(f"--user-data-dir={self.profile_dir}")
            options.add_argument(f"--crash-dumps-dir={self.state_dir / 'crash-dumps'}")
            options.add_argument("--disable-search-engine-choice-screen")
            options.add_argument("--no-first-run")
            options.add_experimental_option(
                "prefs",
                {
                    "download.default_directory": str(self.download_dir),
                    "download.prompt_for_download": False,
                    "download.directory_upgrade": False,
                    "savefile.default_directory": str(self.download_dir),
                },
            )
            if self.headless:
                options.add_argument("--headless=new")
            self._driver = webdriver.Chrome(options=options)
        return self._driver

    def open_url(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Only http and https URLs are allowed")
        self.driver.get(url)
        return self.page_info()

    def page_info(self) -> str:
        driver = self.driver
        limit = int(self.settings_getter("browser.max_page_text_chars"))
        text = driver.find_element("tag name", "body").text[:limit]
        return f"URL: {driver.current_url}\nTitle: {driver.title}\n\n{text}"

    def click(self, css_selector: str) -> str:
        self.driver.find_element("css selector", css_selector).click()
        return self.page_info()

    def type_text(self, css_selector: str, text: str, clear: bool = True) -> str:
        element = self.driver.find_element("css selector", css_selector)
        if clear:
            element.clear()
        element.send_keys(text)
        return f"Entered text in {css_selector}"

    def fill_credentials(
        self,
        username_selector: str,
        password_selector: str,
        username: str,
        password: str,
    ) -> None:
        username_field = self.driver.find_element("css selector", username_selector)
        password_field = self.driver.find_element("css selector", password_selector)
        username_field.clear()
        username_field.send_keys(username)
        password_field.clear()
        password_field.send_keys(password)

    def close(self) -> None:
        if self._driver is not None:
            self._driver.quit()
            self._driver = None
