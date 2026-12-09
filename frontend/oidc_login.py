import base64
import hashlib
import json
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable

import requests


# What a provider answers to prompt=none when it would have to show a page.
SILENT_LOGIN_ERRORS = frozenset(
    {"login_required", "interaction_required", "consent_required", "account_selection_required"}
)


class LoginError(Exception):
    pass


@dataclass(frozen=True)
class OidcConfig:
    authorize_url: str
    token_url: str
    client_id: str
    redirect_uri: str
    scopes: str = "openid email profile"
    ca_file: str | None = None
    end_session_url: str | None = None

    @classmethod
    def from_env(cls, env) -> "OidcConfig | None":
        if env.get("AUTH_ENABLED", "false").lower() not in ("1", "true", "yes"):
            return None
        missing = [
            name
            for name in ("OIDC_AUTHORIZE_URL", "OIDC_TOKEN_URL", "OIDC_CLIENT_ID")
            if not env.get(name)
        ]
        if missing:
            raise ValueError(f"AUTH_ENABLED requires {', '.join(missing)}")
        return cls(
            authorize_url=env["OIDC_AUTHORIZE_URL"],
            token_url=env["OIDC_TOKEN_URL"],
            client_id=env["OIDC_CLIENT_ID"],
            redirect_uri=env.get("OIDC_REDIRECT_URI", "http://localhost:8501/"),
            scopes=env.get("OIDC_SCOPES", "openid email profile"),
            ca_file=env.get("LOCAL_CA_FILE") or None,
            end_session_url=env.get("OIDC_END_SESSION_URL") or None,
        )


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def new_pkce_pair() -> tuple[str, str]:
    # 86 characters; RFC 7636 allows 43-128.
    verifier = secrets.token_urlsafe(64)
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def authorization_url(
    config: OidcConfig, state: str, challenge: str, prompt: str | None = None
) -> str:
    params = {
        "response_type": "code",
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "scope": config.scopes,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if prompt:
        params["prompt"] = prompt
    return f"{config.authorize_url}?{urllib.parse.urlencode(params)}"


def logout_url(config: OidcConfig, id_token: str | None) -> str | None:
    if not config.end_session_url:
        return None
    params = {"client_id": config.client_id, "post_logout_redirect_uri": config.redirect_uri}
    # Without the hint Keycloak asks the user to confirm.
    if id_token:
        params["id_token_hint"] = id_token
    return f"{config.end_session_url}?{urllib.parse.urlencode(params)}"


class PendingLogins:
    # Code verifiers keyed by state, held server-side: the provider's redirect
    # opens a new Streamlit session. Single-use and expiring.

    def __init__(self, ttl_seconds: float = 600, clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def start(self) -> tuple[str, str]:
        state = secrets.token_urlsafe(32)
        verifier, challenge = new_pkce_pair()
        now = self._clock()
        with self._lock:
            self._entries = {
                key: entry
                for key, entry in self._entries.items()
                if now - entry[1] < self._ttl
            }
            self._entries[state] = (verifier, now)
        return state, challenge

    def take(self, state: str) -> str | None:
        with self._lock:
            entry = self._entries.pop(state, None)
        if entry is None or self._clock() - entry[1] >= self._ttl:
            return None
        return entry[0]


def _token_request(config: OidcConfig, form: dict, post) -> dict:
    try:
        response = post(
            config.token_url, data=form, timeout=10, verify=config.ca_file or True
        )
    except requests.RequestException as exc:
        raise LoginError(f"token endpoint unreachable: {exc}") from exc
    if response.status_code != 200:
        try:
            body = response.json()
            reason = body.get("error_description") or body.get("error")
        except ValueError:
            reason = None
        raise LoginError(reason or f"token endpoint returned {response.status_code}")
    tokens = response.json()
    tokens["expires_at"] = time.time() + int(tokens.get("expires_in", 300))
    return tokens


def exchange_code(
    config: OidcConfig, code: str, verifier: str, post=requests.post
) -> dict:
    return _token_request(
        config,
        {
            "grant_type": "authorization_code",
            "client_id": config.client_id,
            "code": code,
            "redirect_uri": config.redirect_uri,
            "code_verifier": verifier,
        },
        post,
    )


def refresh(config: OidcConfig, refresh_token: str, post=requests.post) -> dict:
    tokens = _token_request(
        config,
        {
            "grant_type": "refresh_token",
            "client_id": config.client_id,
            "refresh_token": refresh_token,
        },
        post,
    )
    # Cognito doesn't rotate refresh tokens, so its response has none.
    tokens.setdefault("refresh_token", refresh_token)
    return tokens


def unverified_claims(token: str) -> dict:
    # Display only; the API does the verifying.
    try:
        payload = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return {}
