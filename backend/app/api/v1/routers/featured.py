"""/api/v1/featured — landing-page payload: best demo-ready session + stats."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.schemas.featured import (
    FeaturedOut,
    FeaturedSessionOut,
    FeaturedStatsOut,
)
from app.core.deps import DB
from app.db.repositories import featured as featured_repo

router = APIRouter(tags=["featured"])


@router.get(
    "/featured",
    response_model=FeaturedOut,
    summary="Best demo-ready session to deep-link into, plus dataset headline stats.",
)
async def get_featured(db: DB) -> FeaturedOut:
    """Never 404s.

    On a database with nothing hydrated, ``session`` is null and every stat is
    zero, so the landing page renders an honest empty state instead of an error.

    The two queries run sequentially rather than gathered: one AsyncSession is
    one connection and cannot multiplex concurrent statements.
    """
    session = await featured_repo.get_featured_session(db)
    stats = await featured_repo.get_dataset_stats(db)
    return FeaturedOut(
        session=FeaturedSessionOut.model_validate(session) if session else None,
        stats=FeaturedStatsOut.model_validate(stats),
    )
