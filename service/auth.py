import os
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pwdlib import PasswordHash
from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from service.db import get_db
from service.models import User
from service.schemas import ErrorResponse, RegisterRequest, TokenResponse, UserOut

pwd = PasswordHash.recommended()
EMAIL_ADAPTER: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)

oauth2 = OAuth2PasswordBearer(tokenUrl="/token")


def jwt_secret() -> str:
    secret = os.environ.get("JWT_SECRET", "")
    if len(secret.encode()) < 32:
        raise RuntimeError("Set JWT_SECRET to at least 32 bytes before starting the API")
    return secret


auth_router = APIRouter(tags=["auth"])


@auth_router.post(
    "/register",
    response_model=UserOut,
    status_code=201,
    responses={409: {"model": ErrorResponse, "description": "Email already registered"}},
)
def register(
    payload: RegisterRequest,
    db: Annotated[Session, Depends(get_db)],
) -> UserOut:
    user = User(
        email=payload.email,
        hashed_password=pwd.hash(payload.password),
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="User with this email already exists",
        ) from error

    return UserOut(id=user.id, email=user.email)


def create_token(user_id: int) -> str:
    exp = datetime.now(UTC) + timedelta(minutes=30)

    payload = {
        "sub": str(user_id),
        "exp": exp,
    }

    return jwt.encode(payload, jwt_secret(), algorithm="HS256")


def current_user(
    token: Annotated[str, Depends(oauth2)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    try:
        payload = jwt.decode(
            token,
            jwt_secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise HTTPException(401, headers={"WWW-Authenticate": "Bearer"}) from None

    user = db.get(User, user_id)

    if user is None:
        raise HTTPException(401, headers={"WWW-Authenticate": "Bearer"})

    return user


@auth_router.post(
    "/token",
    response_model=TokenResponse,
    responses={401: {"model": ErrorResponse, "description": "Incorrect email or password"}},
)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    try:
        email = EMAIL_ADAPTER.validate_python(form.username)
    except ValidationError:
        raise HTTPException(status_code=401, detail="Incorrect email or password") from None

    user = db.scalar(select(User).where(User.email == email))

    if not user or not pwd.verify(form.password, user.hashed_password):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password",
        )

    access_token = create_token(user.id)

    return TokenResponse(access_token=access_token, token_type="bearer")
