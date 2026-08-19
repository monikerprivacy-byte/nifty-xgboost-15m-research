from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = Path(__file__).resolve().parent
GATEWAY_URL = "http://127.0.0.1:8900"

app = FastAPI(docs_url=None, redoc_url=None)

client: httpx.AsyncClient | None = None


class ProxyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/"):
            global client
            if client is None:
                client = httpx.AsyncClient(base_url=GATEWAY_URL, timeout=30)
            try:
                body = await request.body()
                headers = dict(request.headers)
                for h in ("host", "content-length"):
                    headers.pop(h, None)
                resp = await client.request(
                    method=request.method,
                    url=path,
                    headers=headers,
                    content=body,
                )
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    headers=dict(resp.headers),
                )
            except Exception as e:
                return JSONResponse(
                    status_code=502, content={"error": f"gateway proxy failed: {e}"}
                )
        return await call_next(request)


app.add_middleware(ProxyMiddleware)


@app.get("/web/{filename:path}")
async def serve_web(filename: str):
    filepath = (ROOT / filename).resolve()
    if not str(filepath).startswith(str(ROOT.resolve())):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    if filepath.is_file():
        return FileResponse(str(filepath))
    return JSONResponse(status_code=404, content={"detail": "Not Found"})


@app.get("/")
async def serve_index():
    index = ROOT / "live_panel.html"
    if index.is_file():
        return FileResponse(str(index))
    return JSONResponse(status_code=404, content={"detail": "Not Found"})


@app.on_event("shutdown")
async def shutdown():
    global client
    if client:
        await client.aclose()
