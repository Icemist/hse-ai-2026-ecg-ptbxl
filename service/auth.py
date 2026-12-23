import os
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from service.db import get_db
from service.models import User
from service.schemas import RegisterRequest, TokenResponse, UserOut

pwd = PasswordHash.recommended()

oauth2 = OAuth2PasswordBearer(tokenUrl="/token")

SECRET = os.environ["JWT_SECRET"]

auth_router = APIRouter(tags=["auth"])


@auth_router.post("/register", response_model=UserOut, status_code=201)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),  # noqa: B008
):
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

    return {
        "id": user.id,
        "email": user.email,
    }


def create_token(user_id: int) -> str:
    exp = datetime.now(UTC) + timedelta(minutes=30)

    payload = {
        "sub": str(user_id),
        "exp": exp,
    }

    return jwt.encode(payload, SECRET, algorithm="HS256")


def current_user(
    token: str = Depends(oauth2),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> User:
    try:
        payload = jwt.decode(token, SECRET, algorithms=["HS256"])
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise HTTPException(401) from None

    user = db.get(User, user_id)

    if user is None:
        raise HTTPException(401)

    return user


@auth_router.post("/token", response_model=TokenResponse)
def login(
    form: OAuth2PasswordRequestForm = Depends(),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
):
    user = db.scalar(select(User).where(User.email == form.username))

    if not user or not pwd.verify(form.password, user.hashed_password):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password",
        )

    access_token = create_token(user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }
