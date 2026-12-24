import json

from fastapi import Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError


async def validation_error_handler(request: Request, exc: Exception) -> Response:
    """Обычный ответ 422, но битые символы Юникода из запроса заменяются на знак вопроса.

    Стандартный обработчик не может записать их в UTF-8 и отвечает 500.
    """
    if not isinstance(exc, RequestValidationError):
        raise exc
    body = json.dumps({"detail": jsonable_encoder(exc.errors())}, ensure_ascii=False)
    return Response(
        body.encode("utf-8", "replace"), status.HTTP_422_UNPROCESSABLE_CONTENT, media_type="application/json"
    )
