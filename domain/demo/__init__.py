"""Demo registry helpers for the V1-X doctor-demo freeze."""

from domain.demo.v1x_demo_case import (
    V1X_DEMO_CASE_ID,
    V1X_HISTORICAL_SEALED_CASE_ID,
    V1X_HISTORICAL_SEALED_RUN_ID,
    assert_v1x_demo_case_resolves,
    demo_case_in_store,
    resolve_v1x_demo_case_id,
)

__all__ = [
    "V1X_DEMO_CASE_ID",
    "V1X_HISTORICAL_SEALED_CASE_ID",
    "V1X_HISTORICAL_SEALED_RUN_ID",
    "assert_v1x_demo_case_resolves",
    "demo_case_in_store",
    "resolve_v1x_demo_case_id",
]
