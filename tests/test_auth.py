import datetime
import time
import uuid
from contextlib import contextmanager

import jwt
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from httpx import ASGITransport, AsyncClient

from app import dependencies
from app.api import query as query_api
from app.config import settings
from app.core.auth import CognitoVerifier, InvalidTokenError, OidcVerifier
from app.dependencies import get_qa_service, get_verifier
from app.main import create_app
from app.services.qa.qa_service import QAService
from app.services.retrieval.base import ChunkResult

pytestmark = pytest.mark.anyio

REGION = "eu-central-1"
POOL_ID = "eu-central-1_TestPool"
CLIENT_ID = "test-app-client"
ISSUER = f"https://cognito-idp.{REGION}.amazonaws.com/{POOL_ID}"
KID = "test-key-1"
KC_ISSUER = "http://localhost:8080/realms/docq"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def serve_keys(monkeypatch, instance, signing_key):
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key(), as_dict=True)
    jwk.update(kid=KID, alg="RS256", use="sig")
    monkeypatch.setattr(instance.jwks_client, "fetch_data", lambda: {"keys": [jwk]})
    return instance


@pytest.fixture
def verifier(monkeypatch, signing_key):
    instance = CognitoVerifier(
        region=REGION, user_pool_id=POOL_ID, app_client_id=CLIENT_ID
    )
    return serve_keys(monkeypatch, instance, signing_key)


@pytest.fixture
def oidc_verifier(monkeypatch, signing_key):
    instance = OidcVerifier(
        issuer=KC_ISSUER,
        jwks_url="http://keycloak.test/realms/docq/protocol/openid-connect/certs",
        audience="docq-api",
    )
    return serve_keys(monkeypatch, instance, signing_key)


def make_token(key, **overrides):
    now = int(time.time())
    claims = {
        "sub": str(uuid.uuid4()),
        "iss": ISSUER,
        "client_id": CLIENT_ID,
        "token_use": "access",
        "scope": "aws.cognito.signin.user.admin",
        "iat": now,
        "exp": now + 3600,
    }
    claims.update(overrides)
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": KID})


def make_oidc_token(key, **overrides):
    now = int(time.time())
    claims = {
        "sub": str(uuid.uuid4()),
        "iss": KC_ISSUER,
        "aud": ["docq-api", "account"],
        "azp": "docq-frontend",
        "typ": "Bearer",
        "iat": now,
        "exp": now + 300,
    }
    claims.update(overrides)
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": KID})


class StubRetriever:
    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        return [
            ChunkResult(
                chunk_id=str(uuid.uuid4()),
                text="The notice period is 30 days.",
                score=0.82,
                document_id=str(uuid.uuid4()),
                document_name="handbook.pdf",
            )
        ]


def make_app(verifier=None):
    app = create_app()
    app.dependency_overrides[get_qa_service] = lambda: QAService(
        retriever=StubRetriever(), prompt_manager=None, llm_provider=None
    )
    if verifier is not None:
        app.dependency_overrides[get_verifier] = lambda: verifier
    return app


async def search(app, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/search", json={"query": "notice period"}, headers=headers
        )


class TestEndpoints:
    async def test_auth_disabled_needs_no_token(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", False)

        response = await search(make_app())

        assert response.status_code == 200

    async def test_missing_token_is_401(self, verifier):
        response = await search(make_app(verifier))

        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    async def test_valid_access_token_is_200(self, verifier, signing_key):
        response = await search(make_app(verifier), make_token(signing_key))

        assert response.status_code == 200
        assert response.json()["chunks"][0]["document_name"] == "handbook.pdf"

    async def test_expired_token_is_401(self, verifier, signing_key):
        token = make_token(signing_key, exp=int(time.time()) - 60)

        response = await search(make_app(verifier), token)

        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    async def test_token_for_another_app_client_is_401(self, verifier, signing_key):
        token = make_token(signing_key, client_id="some-other-client")

        response = await search(make_app(verifier), token)

        assert response.status_code == 401

    async def test_id_token_is_401(self, verifier, signing_key):
        # An ID token is signed by the same pool; only token_use tells it apart.
        token = make_token(signing_key, token_use="id")

        response = await search(make_app(verifier), token)

        assert response.status_code == 401

    async def test_health_and_config_stay_open(self, verifier):
        app = make_app(verifier)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/config")).status_code == 200


class TestVerifier:
    def test_returns_claims(self, verifier, signing_key):
        claims = verifier.verify(make_token(signing_key))

        assert claims["client_id"] == CLIENT_ID
        assert claims["token_use"] == "access"

    def test_rejects_a_signature_from_another_key(self, verifier):
        other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        with pytest.raises(InvalidTokenError):
            verifier.verify(make_token(other_key))

    def test_rejects_another_pools_issuer(self, verifier, signing_key):
        token = make_token(
            signing_key,
            iss=f"https://cognito-idp.{REGION}.amazonaws.com/eu-central-1_Other",
        )

        with pytest.raises(InvalidTokenError):
            verifier.verify(token)

    def test_rejects_a_token_without_client_id(self, verifier, signing_key):
        token = make_token(signing_key)
        claims = jwt.decode(token, options={"verify_signature": False})
        del claims["client_id"]
        token = jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": KID})

        with pytest.raises(InvalidTokenError):
            verifier.verify(token)

    def test_rejects_a_malformed_token(self, verifier):
        with pytest.raises(InvalidTokenError):
            verifier.verify("not-a-jwt")

    def test_needs_a_pool_and_client(self):
        with pytest.raises(ValueError):
            CognitoVerifier(region=REGION, user_pool_id="", app_client_id=CLIENT_ID)


class TestGetVerifier:
    def test_none_when_disabled(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", False)

        assert get_verifier() is None

    def test_built_once_from_settings_when_enabled(self, monkeypatch):
        monkeypatch.setattr(dependencies, "_verifier", None)
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "auth_provider", "cognito")
        monkeypatch.setattr(settings, "cognito_region", REGION)
        monkeypatch.setattr(settings, "cognito_user_pool_id", POOL_ID)
        monkeypatch.setattr(settings, "cognito_app_client_id", CLIENT_ID)

        first = get_verifier()

        assert first.issuer == ISSUER
        assert first.app_client_id == CLIENT_ID
        assert get_verifier() is first

    def test_oidc_provider_builds_an_oidc_verifier(self, monkeypatch):
        monkeypatch.setattr(dependencies, "_verifier", None)
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "auth_provider", "oidc")
        monkeypatch.setattr(settings, "oidc_issuer", KC_ISSUER)
        monkeypatch.setattr(settings, "oidc_jwks_url", f"{KC_ISSUER}/certs")
        monkeypatch.setattr(settings, "oidc_audience", "docq-api")
        monkeypatch.setattr(settings, "oidc_ca_file", "")

        built = get_verifier()

        assert isinstance(built, OidcVerifier)
        assert built.issuer == KC_ISSUER
        assert built.audience == "docq-api"
        assert built.jwks_client.ssl_context is None

    def test_unknown_provider_is_an_error(self, monkeypatch):
        monkeypatch.setattr(dependencies, "_verifier", None)
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "auth_provider", "saml")

        with pytest.raises(ValueError):
            get_verifier()


class TestOidcVerifier:
    def test_accepts_an_access_token_for_the_api(self, oidc_verifier, signing_key):
        claims = oidc_verifier.verify(make_oidc_token(signing_key))

        assert claims["azp"] == "docq-frontend"

    def test_rejects_an_id_token(self, oidc_verifier, signing_key):
        # Same issuer and key; only the audience says it was meant for the UI.
        token = make_oidc_token(signing_key, aud="docq-frontend", typ="ID")

        with pytest.raises(InvalidTokenError):
            oidc_verifier.verify(token)

    def test_rejects_a_token_without_audience(self, oidc_verifier, signing_key):
        token = make_oidc_token(signing_key)
        claims = jwt.decode(token, options={"verify_signature": False})
        del claims["aud"]
        token = jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": KID})

        with pytest.raises(InvalidTokenError):
            oidc_verifier.verify(token)

    def test_rejects_another_realm(self, oidc_verifier, signing_key):
        token = make_oidc_token(signing_key, iss="http://localhost:8080/realms/other")

        with pytest.raises(InvalidTokenError):
            oidc_verifier.verify(token)

    def test_rejects_an_expired_token(self, oidc_verifier, signing_key):
        token = make_oidc_token(signing_key, exp=int(time.time()) - 60)

        with pytest.raises(InvalidTokenError):
            oidc_verifier.verify(token)

    def test_default_roots_without_a_ca_file(self, oidc_verifier):
        assert oidc_verifier.jwks_client.ssl_context is None

    def test_ca_file_trusts_only_that_ca_for_the_key_fetch(self, tmp_path, signing_key):
        ca_file = write_ca_cert(tmp_path, signing_key)

        verifier = OidcVerifier(
            issuer=KC_ISSUER,
            jwks_url="https://localhost:8443/realms/docq/protocol/openid-connect/certs",
            audience="docq-api",
            ca_file=str(ca_file),
        )

        context = verifier.jwks_client.ssl_context
        assert [c["subject"] for c in context.get_ca_certs()] == [
            ((("commonName", "docq test CA"),),)
        ]

    def test_needs_issuer_keys_and_audience(self):
        with pytest.raises(ValueError):
            OidcVerifier(issuer=KC_ISSUER, jwks_url="", audience="docq-api")

    async def test_guards_the_api(self, oidc_verifier, signing_key):
        app = make_app(oidc_verifier)

        assert (await search(app)).status_code == 401
        assert (await search(app, make_oidc_token(signing_key))).status_code == 200


def write_ca_cert(tmp_path, key):
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "docq test CA")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    path = tmp_path / "root.crt"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return path


class FakeLangfuse:
    def create_trace_id(self):
        return "0" * 32

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        class Span:
            trace_id = "0" * 32

            def update(self, **kwargs):
                pass

            def score_trace(self, **kwargs):
                pass

        yield Span()

    def get_current_observation_id(self):
        return "obs"

    def flush(self):
        pass


class StubQAService:
    async def answer_question(self, **kwargs):
        return {"answer": "30 days.", "sources": []}


class TestQueryTraceUser:
    @pytest.fixture
    def traced_users(self, monkeypatch):
        users = []

        @contextmanager
        def record(user_id, **kwargs):
            users.append(user_id)
            yield

        monkeypatch.setattr(query_api, "get_client", lambda: FakeLangfuse())
        monkeypatch.setattr(query_api, "propagate_attributes", record)
        return users

    async def ask(self, app, headers):
        app.dependency_overrides[get_qa_service] = lambda: StubQAService()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/query", json={"question": "notice period?"}, headers=headers
            )

    async def test_trace_user_is_the_token_subject(
        self, traced_users, oidc_verifier, signing_key
    ):
        token = make_oidc_token(signing_key, sub="user-123")
        headers = {"Authorization": f"Bearer {token}", "X-User-Id": "spoofed"}

        response = await self.ask(make_app(oidc_verifier), headers)

        assert response.status_code == 200
        assert traced_users == ["user-123"]

    async def test_without_auth_the_header_names_the_user(
        self, traced_users, monkeypatch
    ):
        monkeypatch.setattr(settings, "auth_enabled", False)

        response = await self.ask(make_app(), {"X-User-Id": "session-user"})

        assert response.status_code == 200
        assert traced_users == ["session-user"]
