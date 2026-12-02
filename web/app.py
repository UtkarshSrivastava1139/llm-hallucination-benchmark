from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from web.routes import analytics, datasets, experiments, models, reports, responses


PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="LLMTrust",
    description="LLM reliability and hallucination evaluation platform",
    version="2.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=PROJECT_ROOT / "web" / "static"),
    name="static",
)

templates = Jinja2Templates(directory=PROJECT_ROOT / "web" / "templates")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid request.",
            "errors": exc.errors(),
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={"detail": str(exc)},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "llmtrust"}


@app.get("/", include_in_schema=False)
@app.get("/overview", include_in_schema=False)
async def overview_page(request: Request):
    return templates.TemplateResponse(
        request,
        "overview.html",
        {"active_page": "overview"},
    )


@app.get("/experiments", include_in_schema=False)
async def experiments_page(request: Request):
    return templates.TemplateResponse(
        request,
        "experiments.html",
        {"active_page": "experiments"},
    )


@app.get("/models", include_in_schema=False)
async def models_page(request: Request):
    return templates.TemplateResponse(
        request,
        "models.html",
        {"active_page": "models"},
    )


@app.get("/comparison", include_in_schema=False)
async def comparison_page(request: Request):
    return templates.TemplateResponse(
        request,
        "comparison.html",
        {"active_page": "comparison"},
    )


@app.get("/methodologies", include_in_schema=False)
async def methodologies_page(request: Request):
    return templates.TemplateResponse(
        request,
        "methodologies.html",
        {"active_page": "methodologies"},
    )


@app.get("/datasets", include_in_schema=False)
async def datasets_page(request: Request):
    return templates.TemplateResponse(
        request,
        "datasets.html",
        {"active_page": "datasets"},
    )


@app.get("/responses", include_in_schema=False)
async def responses_page(request: Request):
    return templates.TemplateResponse(
        request,
        "responses.html",
        {"active_page": "responses"},
    )


@app.get("/hallucinations", include_in_schema=False)
async def hallucinations_page(request: Request):
    return templates.TemplateResponse(
        request,
        "hallucinations.html",
        {"active_page": "hallucinations"},
    )


@app.get("/reports", include_in_schema=False)
async def reports_page(request: Request):
    return templates.TemplateResponse(
        request,
        "reports.html",
        {"active_page": "reports"},
    )


@app.get("/settings", include_in_schema=False)
async def settings_page(request: Request):
    return templates.TemplateResponse(
        request,
        "settings.html",
        {"active_page": "settings"},
    )


app.include_router(analytics.router)
app.include_router(datasets.router)
app.include_router(experiments.router)
app.include_router(models.router)
app.include_router(reports.router)
app.include_router(responses.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "web.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
