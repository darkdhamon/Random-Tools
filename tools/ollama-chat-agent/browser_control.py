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
        self._element_refs: dict[str, tuple[list[object], int, str, int]] = {}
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
        for _ in range(40):
            if driver.execute_script("return document.readyState") == "complete":
                break
            time.sleep(0.1)
        time.sleep(2)
        return self._page_info_with(driver)

    def page_info(self) -> str:
        return self._run(self._page_info_with)

    def _page_info_with(self, driver) -> str:
        limit = int(self.settings_getter("browser.max_page_text_chars"))
        text = driver.find_element("tag name", "body").text[:limit]
        return f"URL: {driver.current_url}\nTitle: {driver.title}\n\n{text}"

    def interactive_elements(self) -> str:
        def operation(driver):
            self._element_refs.clear()
            discovered: list[dict[str, object]] = []
            occurrences: dict[str, int] = {}

            def scan(frame_path: list[object]) -> None:
                elements = driver.execute_script("""
                const selectorFor = (element) => {
                    if (element.id) return `#${CSS.escape(element.id)}`;
                    if (element.name) return `${element.tagName.toLowerCase()}[name="${CSS.escape(element.name)}"]`;
                    const parent = element.parentElement;
                    if (!parent) return element.tagName.toLowerCase();
                    const siblings = [...parent.children].filter(x => x.tagName === element.tagName);
                    return `${selectorFor(parent)} > ${element.tagName.toLowerCase()}:nth-of-type(${siblings.indexOf(element)+1})`;
                };
                const labelFor = element => {
                    const direct = element.getAttribute('aria-label') || element.getAttribute('placeholder') ||
                        element.getAttribute('label') || element.getAttribute('automation-id') ||
                        element.getAttribute('data-id');
                    if (direct) return direct;
                    if (element.labels && element.labels.length) {
                        const text = [...element.labels].map(label => label.innerText || label.textContent || '')
                            .join(' ').trim();
                        if (text) return text;
                    }
                    let root = element.getRootNode();
                    while (root && root.host) {
                        const host = root.host;
                        const inherited = host.getAttribute('aria-label') || host.getAttribute('placeholder') ||
                            host.getAttribute('label') || host.getAttribute('automation-id') ||
                            host.getAttribute('data-id');
                        if (inherited) return inherited;
                        root = host.getRootNode();
                    }
                    return '';
                };
                const all = [];
                const visit = root => {
                    for (const element of root.querySelectorAll('*')) {
                        if (element.matches('a,button,input,select,textarea,[role="button"]')) all.push(element);
                        if (element.shadowRoot) visit(element.shadowRoot);
                    }
                };
                visit(document);
                const visible = all.filter(element => {
                        const style = getComputedStyle(element), rect = element.getBoundingClientRect();
                        return style.display !== 'none' && style.visibility !== 'hidden' && rect.width && rect.height;
                    }).slice(0, 200);
                window.__ollamaAgentElements = visible;
                return visible.map(element => ({
                        selector: element.getRootNode() === document ? selectorFor(element) : '',
                        tag: element.tagName.toLowerCase(),
                        type: element.getAttribute('type') || '', name: element.getAttribute('name') || '',
                        label: labelFor(element),
                        text: (element.innerText || '').trim().slice(0, 160)
                    }));
                """)
                for index, item in enumerate(elements):
                    fingerprint = json.dumps(
                        {key: item.get(key, "") for key in ("tag", "type", "name", "label", "text")},
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    occurrence = occurrences.get(fingerprint, 0)
                    occurrences[fingerprint] = occurrence + 1
                    reference = f"@e{len(discovered) + 1}"
                    self._element_refs[reference] = (list(frame_path), index, fingerprint, occurrence)
                    item["ref"] = reference
                    discovered.append(item)

                for frame in driver.find_elements("tag name", "iframe"):
                    if not frame.is_displayed():
                        continue
                    try:
                        driver.switch_to.frame(frame)
                        scan(frame_path + [frame])
                    except Exception:
                        pass
                    finally:
                        driver.switch_to.default_content()
                        for ancestor in frame_path:
                            driver.switch_to.frame(ancestor)

            driver.switch_to.default_content()
            scan([])
            return json.dumps(discovered, ensure_ascii=False, indent=2)

        return self._run(operation)

    def click(self, css_selector: str) -> str:
        def operation(driver):
            def act() -> None:
                if css_selector.startswith("@e"):
                    self._focus_reference(driver, css_selector)
                    from selenium.webdriver.common.action_chains import ActionChains
                    from selenium.webdriver.common.keys import Keys
                    ActionChains(driver).send_keys(Keys.ENTER).perform()
                    return
                element = self._resolve_element(driver, css_selector)
                self._show_target(driver, element)
                element.click()

            self._retry_stale_reference(css_selector, act)
            return self._page_info_with(driver)

        return self._run(operation)

    def type_text(self, css_selector: str, text: str, clear: bool = True) -> str:
        def operation(driver):
            def act() -> None:
                if css_selector.startswith("@e"):
                    self._validate_text_reference(css_selector)
                    self._focus_reference(driver, css_selector)
                    self._type_focused(driver, text, clear)
                    return
                element = self._resolve_element(driver, css_selector)
                self._show_target(driver, element)
                if clear:
                    element.clear()
                self._type_visible(element, text)

            self._retry_stale_reference(css_selector, act)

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
            def act() -> None:
                if username_selector.startswith("@e") and password_selector.startswith("@e"):
                    self._validate_text_reference(username_selector)
                    self._validate_text_reference(password_selector)
                    self._focus_reference(driver, username_selector)
                    self._type_focused(driver, username, True)
                    self._focus_reference(driver, password_selector)
                    self._type_focused(driver, password, True)
                    return
                username_field = self._resolve_element(driver, username_selector)
                password_field = self._resolve_element(driver, password_selector)
                self._show_target(driver, username_field)
                username_field.clear()
                self._type_visible(username_field, username)
                self._show_target(driver, password_field)
                password_field.clear()
                self._type_visible(password_field, password)

            self._retry_stale_reference([username_selector, password_selector], act)

        self._run(operation)

    def _validate_text_reference(self, reference: str) -> None:
        if reference not in self._element_refs:
            raise ValueError(
                f"Unknown or expired element reference {reference}; call "
                "chrome_interactive_elements again."
            )
        descriptor = json.loads(self._element_refs[reference][2])
        tag = descriptor.get("tag", "")
        input_type = descriptor.get("type", "").casefold()
        allowed_input_types = {"", "text", "email", "password", "search", "tel", "url", "number"}
        if tag == "textarea" or (tag == "input" and input_type in allowed_input_types):
            return
        raise ValueError(
            f"Element {reference} is {tag or 'an element'} type {input_type or 'unknown'}, not a text-entry field. "
            "Use chrome_click for buttons, radios, and checkboxes."
        )

    def _focus_reference(self, driver, reference: str) -> None:
        if reference not in self._element_refs:
            raise ValueError(
                f"Unknown or expired element reference {reference}; call "
                "chrome_interactive_elements again."
            )
        frame_path, index, _, _ = self._element_refs[reference]
        driver.switch_to.default_content()
        for frame in frame_path:
            driver.switch_to.frame(frame)
        focused = driver.execute_script("""
            const element = window.__ollamaAgentElements && window.__ollamaAgentElements[arguments[0]];
            if (!element || !element.isConnected) return false;
            element.scrollIntoView({behavior: 'smooth', block: 'center', inline: 'center'});
            element.focus();
            return true;
        """, index)
        if not focused:
            from selenium.common.exceptions import StaleElementReferenceException
            raise StaleElementReferenceException(f"Element reference {reference} is no longer connected")

    def _type_focused(self, driver, text: str, clear: bool) -> None:
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.keys import Keys
        if clear:
            ActionChains(driver).key_down(Keys.CONTROL).send_keys("a").key_up(Keys.CONTROL).send_keys(Keys.BACKSPACE).perform()
        delay = int(self.settings_getter("browser.typing_delay_ms")) / 1000
        if self.headless or delay <= 0:
            ActionChains(driver).send_keys(text).perform()
            return
        for character in text:
            ActionChains(driver).send_keys(character).perform()
            time.sleep(delay)

    def _retry_stale_reference(
        self,
        selector_or_refs: str | list[str],
        operation: Callable[[], object],
    ):
        references = [selector_or_refs] if isinstance(selector_or_refs, str) else selector_or_refs
        try:
            return operation()
        except Exception as exc:
            refreshable = [reference for reference in references if reference.startswith("@e")]
            if not refreshable or type(exc).__name__ != "StaleElementReferenceException":
                raise
            self.logger.info("browser_element_reference_refresh refs=%s", ",".join(refreshable))
            originals = {reference: self._element_refs.get(reference) for reference in refreshable}
            self.interactive_elements()
            for reference, original in originals.items():
                if original is None:
                    continue
                _, _, fingerprint, occurrence = original
                replacement = next(
                    (value for value in self._element_refs.values()
                     if value[2] == fingerprint and value[3] == occurrence),
                    None,
                )
                if replacement is not None:
                    self._element_refs[reference] = replacement
            return operation()

    def _resolve_element(self, driver, selector_or_ref: str):
        if selector_or_ref.startswith("@e"):
            if selector_or_ref not in self._element_refs:
                raise ValueError(
                    f"Unknown or expired element reference {selector_or_ref}; call "
                    "chrome_interactive_elements again."
                )
            frame_path, index, _, _ = self._element_refs[selector_or_ref]
            driver.switch_to.default_content()
            for frame in frame_path:
                driver.switch_to.frame(frame)
            element = driver.execute_script(
                "return window.__ollamaAgentElements && window.__ollamaAgentElements[arguments[0]];",
                index,
            )
            if element is None:
                raise ValueError(
                    f"Expired element reference {selector_or_ref}; call "
                    "chrome_interactive_elements again."
                )
            return element
        driver.switch_to.default_content()
        return driver.find_element("css selector", selector_or_ref)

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
            self._element_refs.clear()
            self.logger.info("browser_closed")
