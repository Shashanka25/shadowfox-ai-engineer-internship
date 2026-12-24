"""FastAPI application factory.  Run:  uvicorn app.main:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Settings, get_settings
from app.errors import AppError
from app.schemas import ErrorResponse
from app.services.rag_service import RAGService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or RAGService.from_settings(settings)   # loads embedder + persisted indexes once
        yield

    app = FastAPI(title="Production-style RAG Assistant", version="1.0.0", lifespan=lifespan,
                  description="Document-grounded Q&A over PDF / TXT / Markdown with FAISS, LangGraph and streaming.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(router)

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code,
                            content=ErrorResponse(error=exc.code, detail=exc.message).model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"] if p != "body")
        return JSONResponse(status_code=422, content=ErrorResponse(
            error="invalid_request", detail=f"{where}: {first['msg']}" if where else first["msg"]).model_dump())

    return app


app = create_app() if __name__ != "__main__" else None
