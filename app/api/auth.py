from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.api.deps import SessionDep, SettingsDep
from app.schemas.auth import TokenResponse
from app.schemas.common import ErrorResponse
from app.services import auth

router = APIRouter(prefix="/auth", tags=["Авторизация"])


@router.post(
    "/token",
    summary="Получить JWT по логину и паролю",
    responses={401: {"model": ErrorResponse, "description": "Неверный логин или пароль"}},
)
def issue_token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], session: SessionDep, settings: SettingsDep
) -> TokenResponse:
    user = auth.authenticate(session, form.username, form.password)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Неверный логин или пароль", headers={"WWW-Authenticate": "Bearer"}
        )
    return TokenResponse(
        access_token=auth.create_access_token(user, settings), expires_in=settings.jwt_expire_minutes * 60
    )
