"""Validation failures remain active under python -O."""


class VerificationError(ValueError):
    """Saved experimental evidence failed an independent check."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)
