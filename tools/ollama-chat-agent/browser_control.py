"""Small Selenium wrapper exposed to the local model as bounded Chrome tools."""

from __future__ import annotations

import os
import json
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from diagnostics import project_logger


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
        browser_defaults = {
            "browser.max_page_text_chars": 20_000,
            "browser.visual_actions": True,
            "browser.action_delay_ms": 600,
            "browser.typing_delay_ms": 45,
        }
        self.settings_getter = settings_getter or browser_defaults.__getitem__
        self._driver = None
        self.logger = project_logger(self.project_dir)

    @property
    def driver(self):
        if self._driver is None:
            try:
                from selenium import webdriver
                from selenium.webdriver.chrome.service import Service
            except ImportError as exc:
                raise RuntimeError(
                    "Chrome control requires Selenium. Run: pip install -r requirements.txt"
                ) from exc
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            devtools_port = self.profile_dir / "DevToolsActivePort"
            if devtools_port.exists():
                devtools_port.unlink()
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
            service = Service(log_output=str(self.state_dir / "chromedriver.log"))
            self.logger.info("browser_launch headless=%s", self.headless)
            self._driver = webdriver.Chrome(service=service, options=options)
        return self._driver

    def _run(self, operation):
        try:
            return operation(self.driver)
        except Exception as exc:
            message = str(exc).casefold()
            recoverable = any(
                phrase in message
                for phrase in (
                    "invalid session id", "session deleted", "chrome not reachable",
                    "disconnected", "no such window", "target window already closed",
                )
            )
            if not recoverable:
                self.logger.warning("browser_operation_error type=%s recoverable=false", type(exc).__name__)
                raise
            self.logger.warning("browser_session_recovery type=%s", type(exc).__name__)
            self.close()
            return operation(self.driver)

    def open_url(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Only http and https URLs are allowed")
        self.logger.info("browser_navigate host=%s", parsed.hostname or "unknown")
        return self._run(lambda driver: self._open_with(driver, url))

    def _open_with(self, driver, url: str) -> str:
        driver.get(url)
        return self._page_info_with(driver)

    def page_info(self) -> str:
        return self._run(self._page_info_with)

    def _page_info_with(self, driver) -> str:
        limit = int(self.settings_getter("browser.max_page_text_chars"))
        text = driver.find_element("tag name", "body").text[:limit]
        return f"URL: {driver.current_url}\nTitle: {driver.title}\n\n{text}"

    def interactive_elements(self) -> str:
        def operation(driver):
            elements = driver.execute_script("""
                const selectorFor = (element) => {
                    if (element.id) return `#${CSS.escape(element.id)}`;
                    if (element.name) return `${element.tagName.toLowerCase()}[name="${CSS.escape(element.name)}"]`;
                    const parent = element.parentElement;
                    if (!parent) return element.tagName.toLowerCase();
                    const siblings = [...parent.children].filter(x => x.tagName === element.tagName);
                    return `${selectorFor(parent)} > ${element.tagName.toLowerCase()}:nth-of-type(${siblings.indexOf(element)+1})`;
                };
                return [...document.querySelectorAll('a,button,input,select,textarea,[role="button"]')]
                    .filter(element => {
                        const style = getComputedStyle(element), rect = element.getBoundingClientRect();
                        return style.display !== 'none' && style.visibility !== 'hidden' && rect.width && rect.height;
                    }).slice(0, 200).map(element => ({
                        selector: selectorFor(element), tag: element.tagName.toLowerCase(),
                        type: element.getAttribute('type') || '', name: element.getAttribute('name') || '',
                        label: element.getAttribute('aria-label') || element.getAttribute('placeholder') || '',
                        text: (element.innerText || '').trim().slice(0, 160)
                    }));
            """)
            return json.dumps(elements, ensure_ascii=False, indent=2)

        return self._run(operation)

    def click(self, css_selector: str) -> str:
        def operation(driver):
            element = driver.find_element("css selector", css_selector)
            self._show_target(driver, element)
            element.click()
            return self._page_info_with(driver)

        return self._run(operation)

    def type_text(self, css_selector: str, text: str, clear: bool = True) -> str:
        def operation(driver):
            element = driver.find_element("css selector", css_selector)
            self._show_target(driver, element)
            if clear:
                element.clear()
            self._type_visible(element, text)

        self._run(operation)
        return f"Entered text in {css_selector}"

    def fill_credentials(
        self,
        username_selector: str,
        password_selector: str,
        username: str,
        password: str,
    ) -> None:
        def operation(driver):
            username_field = driver.find_element("css selector", username_selector)
            password_field = driver.find_element("css selector", password_selector)
            self._show_target(driver, username_field)
            username_field.clear()
            self._type_visible(username_field, username)
            self._show_target(driver, password_field)
            password_field.clear()
            self._type_visible(password_field, password)

        self._run(operation)

    def _type_visible(self, element, text: str) -> None:
        delay = int(self.settings_getter("browser.typing_delay_ms")) / 1000
        if self.headless or delay <= 0:
            element.send_keys(text)
            return
        for character in text:
            element.send_keys(character)
            time.sleep(delay)

    def _show_target(self, driver, element) -> None:
        if self.headless or not bool(self.settings_getter("browser.visual_actions")):
            return
        duration = int(self.settings_getter("browser.action_delay_ms"))
        script = """
            const element = arguments[0], duration = arguments[1], done = arguments[arguments.length - 1];
            element.scrollIntoView({behavior: 'smooth', block: 'center', inline: 'center'});
            let cursor = document.getElementById('__ollama_agent_cursor');
            if (!cursor) {
                cursor = document.createElement('div');
                cursor.id = '__ollama_agent_cursor';
                Object.assign(cursor.style, {position:'fixed', width:'18px', height:'18px',
                    borderRadius:'50%', background:'#ff3b30', border:'2px solid white',
                    boxShadow:'0 1px 5px #000', zIndex:'2147483647', pointerEvents:'none',
                    left:'12px', top:'12px'});
                document.documentElement.appendChild(cursor);
            }
            setTimeout(() => {
                const rect = element.getBoundingClientRect();
                cursor.style.transition = `left ${duration}ms linear, top ${duration}ms linear`;
                cursor.style.left = `${rect.left + rect.width / 2 - 9}px`;
                cursor.style.top = `${rect.top + rect.height / 2 - 9}px`;
                const oldOutline = element.style.outline;
                element.style.outline = '3px solid #ff3b30';
                setTimeout(() => { element.style.outline = oldOutline; done(); }, duration + 150);
            }, 250);
        """
        driver.set_script_timeout(max(5, duration / 1000 + 3))
        driver.execute_async_script(script, element, duration)

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.quit()
            except Exception:
                pass
            self._driver = None
            self.logger.info("browser_closed")
