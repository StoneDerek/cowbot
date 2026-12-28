"""Plain messages for the ways a request to Cohere can fail."""

import cohere
import httpx
from cohere.errors.invalid_token_error import InvalidTokenError

GENERAL = "Something went wrong while getting an answer. Try again."

MESSAGES: list[tuple[tuple[type[Exception], ...], str]] = [
    (
        (cohere.UnauthorizedError, cohere.ForbiddenError, InvalidTokenError),
        "Cohere rejected the API key. Check COHERE_API_KEY in your .env file.",
    ),
    (
        (cohere.TooManyRequestsError,),
        "Cohere's request limit was reached. Wait a minute and try again. "
        "Trial keys also have a monthly limit.",
    ),
    (
        (cohere.NotFoundError,),
        "Cohere doesn't offer one of the models CowBot is set to use. "
        "Check the model names in your .env file.",
    ),
    (
        (httpx.TimeoutException, cohere.GatewayTimeoutError),
        "Cohere took too long to answer. Try again.",
    ),
    (
        (httpx.TransportError,),
        "Couldn't reach Cohere. Check your internet connection and try again.",
    ),
]


def friendly(error: Exception) -> str:
    for types, message in MESSAGES:
        if isinstance(error, types):
            return message
    return GENERAL
