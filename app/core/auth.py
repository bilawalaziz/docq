import ssl
from typing import NoReturn, Protocol

import jwt

from app.core.logging import get_logger

logger = get_logger(__name__)


class InvalidTokenError(Exception):
    pass


class TokenVerifier(Protocol):
    def verify(self, token: str) -> dict: ...


class _JwksVerifier:
    required_claims = ["exp", "iss"]

    def __init__(
        self,
        issuer: str,
        jwks_url: str,
        audience: str | None = None,
        ca_file: str | None = None,
    ):
        self.issuer = issuer
        self.audience = audience
        # Scoped to the key fetch. SSL_CERT_FILE would replace the trusted
        # roots of every client in the process.
        context = ssl.create_default_context(cafile=ca_file) if ca_file else None
        self.jwks_client = jwt.PyJWKClient(
            jwks_url, cache_keys=True, ssl_context=context
        )

    def verify(self, token: str) -> dict:
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                audience=self.audience,
                options={"require": self.required_claims},
            )
        except jwt.PyJWTError as exc:
            self._reject(str(exc))
        self._check_claims(claims)
        return claims

    def _check_claims(self, claims: dict) -> None:
        pass

    @staticmethod
    def _reject(reason: str) -> NoReturn:
        logger.info("token rejected", reason=reason)
        raise InvalidTokenError(reason)


class CognitoVerifier(_JwksVerifier):
    # Cognito access tokens have no aud; the app client is in client_id.
    required_claims = ["exp", "iss", "token_use", "client_id"]

    def __init__(self, region: str, user_pool_id: str, app_client_id: str):
        if not user_pool_id or not app_client_id:
            raise ValueError(
                "AUTH_PROVIDER=cognito requires COGNITO_USER_POOL_ID and "
                "COGNITO_APP_CLIENT_ID"
            )
        issuer = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"
        super().__init__(issuer, f"{issuer}/.well-known/jwks.json")
        self.app_client_id = app_client_id

    def _check_claims(self, claims: dict) -> None:
        if claims["token_use"] != "access":
            self._reject("not an access token")
        if claims["client_id"] != self.app_client_id:
            self._reject("issued to another app client")


class OidcVerifier(_JwksVerifier):
    # An ID token's aud is the UI's client, so the audience check refuses it.
    required_claims = ["exp", "iss", "aud"]

    def __init__(
        self, issuer: str, jwks_url: str, audience: str, ca_file: str | None = None
    ):
        if not issuer or not jwks_url or not audience:
            raise ValueError(
                "AUTH_PROVIDER=oidc requires OIDC_ISSUER, OIDC_JWKS_URL and "
                "OIDC_AUDIENCE"
            )
        super().__init__(issuer, jwks_url, audience=audience, ca_file=ca_file)
