"""Windows Hello verification for revealing sensitive transcript details."""

from __future__ import annotations

import asyncio


async def _verify(message: str) -> tuple[bool, str]:
    try:
        from winrt.windows.security.credentials.ui import (
            UserConsentVerificationResult,
            UserConsentVerifier,
            UserConsentVerifierAvailability,
        )
    except ImportError:
        return False, "Windows Hello support is not installed. Reinstall requirements.txt."
    availability = await UserConsentVerifier.check_availability_async()
    if availability != UserConsentVerifierAvailability.AVAILABLE:
        return False, f"Windows Hello is unavailable: {availability.name.replace('_', ' ').title()}."
    result = await UserConsentVerifier.request_verification_async(message)
    if result == UserConsentVerificationResult.VERIFIED:
        return True, "Identity verified."
    return False, f"Windows Hello did not verify identity: {result.name.replace('_', ' ').title()}."


def verify_identity(message: str) -> tuple[bool, str]:
    try:
        return asyncio.run(_verify(message))
    except Exception as exc:
        return False, f"Windows Hello verification failed: {type(exc).__name__}."
