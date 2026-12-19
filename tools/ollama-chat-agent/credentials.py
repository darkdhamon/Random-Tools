"""Use project portable credentials without exposing plaintext to the model."""

from __future__ import annotations

import json
import base64
import hmac
import os
from pathlib import Path
from typing import Callable

from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


def decrypt_portable_credential(
    credential_path: Path,
    passphrase_prompt: Callable[[str], str | None],
) -> tuple[str, str, str]:
    if not credential_path.name.casefold().endswith("credential.portable.json"):
        raise ValueError("Only *Credential.portable.json records are supported")
    passphrase = os.getenv("JOB_SEARCH_SECRET_PASSPHRASE")
    if not passphrase:
        passphrase = passphrase_prompt("Portable credential passphrase")
    if not passphrase:
        raise RuntimeError("Credential use was cancelled because no passphrase was provided")
    try:
        record = json.loads(credential_path.read_text(encoding="utf-8-sig"))
        iterations = int(record["iterations"])
        if not 100_000 <= iterations <= 2_000_000:
            raise ValueError("Portable credential iterations are outside the supported range")
        salt = base64.b64decode(record["salt"], validate=True)
        iv = base64.b64decode(record["iv"], validate=True)
        ciphertext = base64.b64decode(record["ciphertext"], validate=True)
        expected_mac = base64.b64decode(record["mac"], validate=True)
        key_material = PBKDF2HMAC(
            algorithm=hashes.SHA256(), length=64, salt=salt, iterations=iterations
        ).derive(passphrase.encode("utf-8"))
        aes_key, mac_key = key_material[:32], key_material[32:]
        actual_mac = hmac.digest(
            mac_key,
            b"portable-credential-v1" + salt + iv + ciphertext,
            "sha256",
        )
        if not hmac.compare_digest(expected_mac, actual_mac):
            raise RuntimeError("Portable credential validation failed; verify the passphrase")
        decryptor = Cipher(algorithms.AES(aes_key), modes.CBC(iv)).decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        password = (unpadder.update(padded) + unpadder.finalize()).decode("utf-8")
        site = str(record["site"])
        username = str(record["username"])
    except (KeyError, TypeError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Portable credential record is invalid or the passphrase is incorrect") from exc
    finally:
        passphrase = ""
    if not username or not password:
        raise RuntimeError("Portable credential record did not contain usable login fields")
    return site, username, password


def redact_tool_arguments(tool_name: str, arguments: object) -> object:
    sensitive_names = ("password", "passphrase", "secret", "token", "credential")
    if isinstance(arguments, dict):
        redacted = {}
        for key, value in arguments.items():
            lowered = str(key).casefold()
            if any(part in lowered for part in sensitive_names):
                redacted[key] = "[REDACTED]"
            elif tool_name == "chrome_type_text" and lowered == "text":
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_tool_arguments(tool_name, value)
        return redacted
    if isinstance(arguments, list):
        return [redact_tool_arguments(tool_name, value) for value in arguments]
    return arguments
