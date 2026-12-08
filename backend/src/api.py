from fastapi import FastAPI

from schemas.health import HealthResponse

app = FastAPI(
    title="Chroma API",
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")
