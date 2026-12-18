"""Grader factory and exports for evals (UC-01 Focus)."""

from typing import Dict, Type
from evals.graders.base_grader import BaseUCGrader
from evals.graders.uc01_grader import UC01Grader
from evals.graders.uc06_grader import UC06Grader

# Hệ thống hiện tại tập trung chuyên biệt vào UC-01 (đã hoàn thiện code) và UC-06
ACTIVE_UC_KEYS = ["uc01", "uc06"]

GRADER_REGISTRY: Dict[str, Type[BaseUCGrader]] = {
    "uc01": UC01Grader,
    "uc06": UC06Grader,
}


def get_grader(uc_id: str = "uc01") -> BaseUCGrader:
    uc_key = uc_id.lower().replace("-", "")
    if uc_key in GRADER_REGISTRY:
        return GRADER_REGISTRY[uc_key]()
    raise ValueError(
        f"Hiện tại hệ thống chỉ đánh giá Use Case UC-01 đã hoàn thiện code (yêu cầu '{uc_id}')."
    )

