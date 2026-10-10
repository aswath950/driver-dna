"""The ETL CLI reports an OpenF1 401 as one clear line, not a traceback.

During a live F1 session OpenF1 refuses every unauthenticated call (past
sessions included); the reason is in the response's JSON ``detail``.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import responses

from app.etl import __main__ as cli
from src.openf1 import OpenF1AuthError, OpenF1Client

_DETAIL = (
    "Live F1 session in progress. Global API access (including past sessions) "
    "is restricted to authenticated users until the session ends."
)


@responses.activate
def test_401_detail_is_in_the_raised_error() -> None:
    responses.add(
        responses.GET,
        "https://api.openf1.org/v1/laps",
        json={"detail": _DETAIL},
        status=401,
    )
    with pytest.raises(OpenF1AuthError) as ei:
        OpenF1Client()._get("laps", {"session_key": 1})
    assert _DETAIL in str(ei.value)
    assert ei.value.detail == _DETAIL


def test_cli_prints_one_line_and_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(
        cli.refresh_session_key,
        "run",
        side_effect=OpenF1AuthError(f"OpenF1 API returned 401 Unauthorized: {_DETAIL}", _DETAIL),
    ):
        rc = cli.main(["refresh-session-key", "--session-id", "1"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() == f"error: OpenF1 refused the request (401): {_DETAIL}"
    assert "Traceback" not in err
