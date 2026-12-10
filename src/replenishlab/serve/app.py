"""The policy server: HTTP around the recommender and the decision log (FR-SRV-01 to 03).

Needs the ``serve`` extra (FastAPI and uvicorn). Endpoints, architecture
specification, section 7:

    GET  /v1/health             what is loaded
    POST /v1/recommendations    recommendations for a list of item states
    POST /v1/decisions          what the planner actually ordered
    GET  /v1/items/{item_id}    an item's profile and training-range status
    POST /v1/profiles/refresh   calibrate again from freshly extracted tables

When a token is set, every endpoint but the health check asks for it in an
``Authorization: Bearer`` header.
"""

from __future__ import annotations

import datetime as dt
import hmac
import threading
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from replenishlab import __version__
from replenishlab.schema.tables import DEFAULT_LOCATION
from replenishlab.serve.log import DecisionLog
from replenishlab.serve.recommender import ItemState, Recommendation, Recommender

MAX_ITEMS = 5000


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecommendationRequest(_Model):
    items: list[ItemState] = Field(max_length=MAX_ITEMS)


class RecommendationResponse(_Model):
    recommendations: list[Recommendation]


class Decision(_Model):
    """What was ordered for one item. No name, no user: who decided is not stored."""

    item_id: str
    location_id: str = DEFAULT_LOCATION
    quantity: float = Field(ge=0)
    recommendation_id: str | None = None
    decided_at: dt.datetime | None = None
    order_reference: str | None = None


class DecisionRequest(_Model):
    decisions: list[Decision] = Field(max_length=MAX_ITEMS)


class DecisionResponse(_Model):
    recorded: int
    linked: int
    recommendation_ids: list[str | None]


class Server:
    """What the endpoints share: the recommender in use, the log, and how to refresh."""

    def __init__(
        self,
        recommender: Recommender,
        log: DecisionLog,
        *,
        token: str | None = None,
        refresh: Callable[[], Recommender] | None = None,
    ) -> None:
        self.recommender, self.log, self.token = recommender, log, token
        self._refresh = refresh
        self._refreshing = threading.Lock()

    @property
    def can_refresh(self) -> bool:
        return self._refresh is not None

    def refresh(self) -> Recommender:
        if self._refresh is None:
            raise RuntimeError("no data folder was given to refresh from")
        with self._refreshing:
            self.recommender = self._refresh()
        return self.recommender


def create_app(server: Server) -> FastAPI:
    """The HTTP application of a server."""
    app = FastAPI(
        title="ReplenishLab policy server",
        version=__version__,
        description="Order recommendations for item states, with a decision log.",
    )

    def authorized(authorization: Annotated[str | None, Header()] = None) -> None:
        if server.token is None:
            return
        given = (authorization or "").removeprefix("Bearer ").removeprefix("bearer ")
        if not hmac.compare_digest(given.encode(), server.token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong token")

    guarded = [Depends(authorized)]

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            **server.recommender.describe(),
            "log": server.log.counts(),
            "can_refresh": server.can_refresh,
        }

    @app.post("/v1/recommendations", dependencies=guarded)
    def recommendations(request: RecommendationRequest) -> RecommendationResponse:
        made = server.recommender.recommend(request.items)
        server.log.record(request.items, made)
        return RecommendationResponse(recommendations=made)

    @app.post("/v1/decisions", dependencies=guarded)
    def decisions(request: DecisionRequest) -> DecisionResponse:
        linked = [
            server.log.decide(
                item_id=decision.item_id,
                location_id=decision.location_id,
                quantity=decision.quantity,
                recommendation_id=decision.recommendation_id,
                decided_at=decision.decided_at,
                order_reference=decision.order_reference,
            )
            for decision in request.decisions
        ]
        return DecisionResponse(
            recorded=len(linked),
            linked=sum(found is not None for found in linked),
            recommendation_ids=linked,
        )

    @app.get("/v1/items/{item_id}", dependencies=guarded)
    def item(item_id: str, location_id: str = DEFAULT_LOCATION) -> dict[str, Any]:
        found = server.recommender.item(item_id, location_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"no profile for item {item_id!r}")
        return found

    @app.post("/v1/profiles/refresh", dependencies=guarded)
    def refresh() -> dict[str, Any]:
        if not server.can_refresh:
            raise HTTPException(
                status_code=409, detail="the server was started without a data folder"
            )
        try:
            fresh = server.refresh()
        except Exception as error:
            # The profiles in use stay in use: a failed refresh changes nothing.
            raise HTTPException(status_code=422, detail=f"refresh failed: {error}") from error
        return {"status": "refreshed", **fresh.describe()}

    return app
