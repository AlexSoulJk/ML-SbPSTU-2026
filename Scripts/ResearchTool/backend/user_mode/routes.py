from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .service import point_context, resource_status


router = APIRouter(prefix="/api/user", tags=["User workspace"])


class PointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    lon: float = Field(ge=-180, lt=180)
    lat: float = Field(ge=-80, le=84)


@router.get("/resources")
def resources(request: Request) -> dict:
    return resource_status(request.app.state.runtime)


@router.post("/points", status_code=201)
def select_point(point: PointRequest, request: Request, response: Response) -> dict:
    try:
        selected = point_context(point.lon, point.lat)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    readiness = resource_status(request.app.state.runtime, selected)
    if not readiness["resource_files_available"] or not readiness["coverage_available"]:
        response.status_code = 200
        return {
            "context": {**selected, "status": "UNAVAILABLE"},
            "resources": readiness, "selection_saved": False,
        }
    context = request.app.state.user_store.save_selection(selected)
    return {"context": context, "resources": readiness, "selection_saved": True}


@router.get("/history")
def history(request: Request, limit: int = Query(default=30, ge=1, le=100)) -> dict:
    return {"items": request.app.state.user_store.history(limit)}


@router.get("/analyses/{analysis_id}")
def analysis(analysis_id: str, request: Request) -> dict:
    context = request.app.state.user_store.get(analysis_id)
    if context is None:
        raise HTTPException(status_code=404, detail="Анализ не найден")
    return {
        "context": context, "resources": resource_status(request.app.state.runtime, context),
        "selection_saved": True,
    }
