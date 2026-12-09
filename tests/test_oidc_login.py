import base64
import hashlib
import urllib.parse

import pytest
import requests

from frontend.oidc_login import (
    LoginError,
    OidcConfig,
    PendingLogins,
    authorization_url,
    exchange_code,
    logout_url,
    new_pkce_pair,
    refresh,
    unverified_claims,
)

CONFIG = OidcConfig(
    authorize_url="http://localhost:8080/realms/docq/protocol/openid-connect/auth",
    token_url="http://keycloak:8080/realms/docq/protocol/openid-connect/token",
    client_id="docq-frontend",
    redirect_uri="http://localhost:8501/",
)


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class RecordingPost:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, url, data, timeout, verify=True):
        self.calls.append((url, data))
        self.verify = verify
        return self.response


class TestPkcePair:
    def test_challenge_is_s256_of_the_verifier(self):
        verifier, challenge = new_pkce_pair()

        digest = hashlib.sha256(verifier.encode()).digest()
        assert challenge == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    def test_verifier_length_is_within_rfc_7636(self):
        verifier, _ = new_pkce_pair()

        assert 43 <= len(verifier) <= 128

    def test_pairs_are_not_reused(self):
        assert new_pkce_pair() != new_pkce_pair()


class TestAuthorizationUrl:
    def test_sends_challenge_not_verifier(self):
        url = authorization_url(CONFIG, "state-1", "challenge-1")

        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert url.startswith(CONFIG.authorize_url + "?")
        assert query["response_type"] == ["code"]
        assert query["client_id"] == ["docq-frontend"]
        assert query["redirect_uri"] == ["http://localhost:8501/"]
        assert query["state"] == ["state-1"]
        assert query["code_challenge"] == ["challenge-1"]
        assert query["code_challenge_method"] == ["S256"]
        assert "code_verifier" not in query
        assert "prompt" not in query

    def test_silent_sign_in_asks_for_no_login_page(self):
        url = authorization_url(CONFIG, "state-1", "challenge-1", prompt="none")

        assert urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["prompt"] == ["none"]


class TestLogoutUrl:
    END = "http://localhost:8080/realms/docq/protocol/openid-connect/logout"

    def test_none_without_an_end_session_url(self):
        assert logout_url(CONFIG, "id-token") is None

    def test_returns_to_the_app_with_the_id_token_as_hint(self):
        config = OidcConfig(**{**CONFIG.__dict__, "end_session_url": self.END})

        url = logout_url(config, "id-token")

        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert url.startswith(self.END + "?")
        assert query["post_logout_redirect_uri"] == ["http://localhost:8501/"]
        assert query["client_id"] == ["docq-frontend"]
        assert query["id_token_hint"] == ["id-token"]

    def test_no_hint_without_an_id_token(self):
        config = OidcConfig(**{**CONFIG.__dict__, "end_session_url": self.END})

        assert "id_token_hint" not in logout_url(config, None)


class TestPendingLogins:
    def test_verifier_matches_the_challenge_it_was_started_with(self):
        pending = PendingLogins()
        state, challenge = pending.start()

        verifier = pending.take(state)

        digest = hashlib.sha256(verifier.encode()).digest()
        assert base64.urlsafe_b64encode(digest).rstrip(b"=").decode() == challenge

    def test_each_state_is_single_use(self):
        pending = PendingLogins()
        state, _ = pending.start()

        assert pending.take(state) is not None
        assert pending.take(state) is None

    def test_unknown_state_finds_nothing(self):
        assert PendingLogins().take("forged") is None

    def test_expired_entry_finds_nothing(self):
        now = [1000.0]
        pending = PendingLogins(ttl_seconds=600, clock=lambda: now[0])
        state, _ = pending.start()

        now[0] += 601

        assert pending.take(state) is None

    def test_expired_entries_are_dropped_on_the_next_start(self):
        now = [1000.0]
        pending = PendingLogins(ttl_seconds=600, clock=lambda: now[0])
        pending.start()
        now[0] += 601

        pending.start()

        assert len(pending._entries) == 1


class TestTokenRequests:
    def test_exchange_sends_the_verifier(self):
        post = RecordingPost(
            FakeResponse(200, {"access_token": "a", "refresh_token": "r", "expires_in": 300})
        )

        tokens = exchange_code(CONFIG, "code-1", "verifier-1", post=post)

        url, form = post.calls[0]
        assert url == CONFIG.token_url
        assert form == {
            "grant_type": "authorization_code",
            "client_id": "docq-frontend",
            "code": "code-1",
            "redirect_uri": "http://localhost:8501/",
            "code_verifier": "verifier-1",
        }
        assert tokens["access_token"] == "a"
        assert tokens["expires_at"] > 0

    def test_provider_refusal_is_a_login_error(self):
        post = RecordingPost(
            FakeResponse(
                400,
                {"error": "invalid_grant", "error_description": "PKCE verification failed"},
            )
        )

        with pytest.raises(LoginError, match="PKCE verification failed"):
            exchange_code(CONFIG, "code-1", "wrong", post=post)

    def test_non_json_error_is_still_a_login_error(self):
        post = RecordingPost(FakeResponse(502, ValueError("not json")))

        with pytest.raises(LoginError, match="502"):
            exchange_code(CONFIG, "code-1", "v", post=post)

    def test_unreachable_provider_is_a_login_error(self):
        def post(url, data, timeout, verify=True):
            raise requests.ConnectionError("refused")

        with pytest.raises(LoginError, match="unreachable"):
            exchange_code(CONFIG, "code-1", "v", post=post)

    def test_refresh_keeps_a_refresh_token_the_provider_did_not_rotate(self):
        # Cognito answers a refresh with new access and ID tokens only.
        post = RecordingPost(FakeResponse(200, {"access_token": "a2", "expires_in": 3600}))

        tokens = refresh(CONFIG, "r1", post=post)

        assert post.calls[0][1]["grant_type"] == "refresh_token"
        assert tokens["refresh_token"] == "r1"


class TestLocalCa:
    def test_default_roots_without_a_ca_file(self):
        post = RecordingPost(FakeResponse(200, {"access_token": "a"}))

        exchange_code(CONFIG, "code-1", "v", post=post)

        assert post.verify is True

    def test_ca_file_is_used_for_the_token_call(self):
        config = OidcConfig(**{**CONFIG.__dict__, "ca_file": "caddy/root.crt"})
        post = RecordingPost(FakeResponse(200, {"access_token": "a"}))

        exchange_code(config, "code-1", "v", post=post)

        assert post.verify == "caddy/root.crt"


class TestConfig:
    def test_off_unless_enabled(self):
        assert OidcConfig.from_env({}) is None
        assert OidcConfig.from_env({"AUTH_ENABLED": "false"}) is None

    def test_enabled_needs_the_provider_urls(self):
        with pytest.raises(ValueError, match="OIDC_TOKEN_URL"):
            OidcConfig.from_env(
                {
                    "AUTH_ENABLED": "true",
                    "OIDC_AUTHORIZE_URL": "http://x/auth",
                    "OIDC_CLIENT_ID": "c",
                }
            )

    def test_reads_the_settings(self):
        config = OidcConfig.from_env(
            {
                "AUTH_ENABLED": "true",
                "OIDC_AUTHORIZE_URL": "http://x/auth",
                "OIDC_TOKEN_URL": "http://x/token",
                "OIDC_CLIENT_ID": "c",
            }
        )

        assert config.token_url == "http://x/token"
        assert config.redirect_uri == "http://localhost:8501/"
        assert config.ca_file is None
        assert config.end_session_url is None

    def test_reads_the_end_session_url(self):
        config = OidcConfig.from_env(
            {
                "AUTH_ENABLED": "true",
                "OIDC_AUTHORIZE_URL": "http://x/auth",
                "OIDC_TOKEN_URL": "http://x/token",
                "OIDC_CLIENT_ID": "c",
                "OIDC_END_SESSION_URL": "http://x/logout",
            }
        )

        assert config.end_session_url == "http://x/logout"

    def test_reads_the_local_ca(self):
        config = OidcConfig.from_env(
            {
                "AUTH_ENABLED": "true",
                "OIDC_AUTHORIZE_URL": "https://x/auth",
                "OIDC_TOKEN_URL": "https://x/token",
                "OIDC_CLIENT_ID": "c",
                "LOCAL_CA_FILE": "caddy/root.crt",
            }
        )

        assert config.ca_file == "caddy/root.crt"


class TestUnverifiedClaims:
    def test_reads_the_payload(self):
        payload = base64.urlsafe_b64encode(b'{"email": "demo@docq.local"}').rstrip(b"=")
        token = f"h.{payload.decode()}.s"

        assert unverified_claims(token) == {"email": "demo@docq.local"}

    def test_garbage_is_empty(self):
        assert unverified_claims("") == {}
        assert unverified_claims("a.!!!.c") == {}
