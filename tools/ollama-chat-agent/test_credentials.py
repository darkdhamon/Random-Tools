import base64
import hmac
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent import ToolRegistry
from credentials import decrypt_portable_credential, redact_tool_arguments
from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


class CredentialTests(unittest.TestCase):
    def test_decrypts_portable_format(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "Example Credential.portable.json"
            salt, iv = os.urandom(16), os.urandom(16)
            key_material = PBKDF2HMAC(
                algorithm=hashes.SHA256(), length=64, salt=salt, iterations=100_000
            ).derive(b"test-passphrase")
            padder = padding.PKCS7(128).padder()
            padded = padder.update(b"test-password") + padder.finalize()
            encryptor = Cipher(algorithms.AES(key_material[:32]), modes.CBC(iv)).encryptor()
            ciphertext = encryptor.update(padded) + encryptor.finalize()
            mac = hmac.digest(
                key_material[32:], b"portable-credential-v1" + salt + iv + ciphertext, "sha256"
            )
            path.write_text(json.dumps({
                "site": "Example", "username": "person", "iterations": 100_000,
                "salt": base64.b64encode(salt).decode(), "iv": base64.b64encode(iv).decode(),
                "ciphertext": base64.b64encode(ciphertext).decode(),
                "mac": base64.b64encode(mac).decode(),
            }), encoding="utf-8")
            self.assertEqual(
                decrypt_portable_credential(path, lambda _prompt: "test-passphrase"),
                ("Example", "person", "test-password"),
            )

    def test_sensitive_tool_arguments_are_redacted(self):
        self.assertEqual(
            redact_tool_arguments("chrome_type_text", {"css_selector": "#field", "text": "secret"}),
            {"css_selector": "#field", "text": "[REDACTED]"},
        )
        self.assertEqual(
            redact_tool_arguments("anything", {"password": "secret", "nested": {"token": "abc"}}),
            {"password": "[REDACTED]", "nested": {"token": "[REDACTED]"}},
        )

    def test_portable_password_is_filled_but_never_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            account = root / "Account Access"
            account.mkdir()
            credential = account / "Example Credential.portable.json"
            credential.write_text("{}", encoding="utf-8")
            browser = MagicMock()
            tools = ToolRegistry(root, browser=browser, passphrase_prompt=lambda _prompt: "passphrase")
            with patch(
                "agent.decrypt_portable_credential",
                return_value=("Example", "person", "top-secret"),
            ):
                result = tools.call(
                    "chrome_fill_portable_credential",
                    {
                        "credential_path": "Account Access/Example Credential.portable.json",
                        "username_selector": "#username",
                        "password_selector": "#password",
                    },
                )
            browser.fill_credentials.assert_called_once_with(
                "#username", "#password", "person", "top-secret"
            )
            self.assertNotIn("person", result)
            self.assertNotIn("top-secret", result)


if __name__ == "__main__":
    unittest.main()
