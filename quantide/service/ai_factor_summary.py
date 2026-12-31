"""Use the factor audit and study records for the closing execution summary."""

from __future__ import annotations

import re
from typing import Any

from quantide.service.ai_progress import tool_message


def wind_only(kind: str, request: str, arguments: dict[str, Any]) -> bool:
    """Honor explicit scope even when the model omits the optional tool flag."""
    if kind != "factor":
        return False
    if arguments.get("stop_after_pass") is True:
        return True
    text = re.sub(r"\s+", "", request.lower())
    return bool(
        re.search(
            r"只(?:需|要)?(?:做|跑|执行|运行|验证|到)?(?:因子)?风洞|"
            r"风洞.{0,24}(?:到此为止|后停止|后结束|就停|即可)|"
            r"(?:不要|不必|不需要|无需|不用|不|跳过)(?:再|自动)?(?:做|跑|计算|分析|执行|进行)?ic|"
            r"windtunnelonly|stopafter(?:the)?windtunnel|skipic",
            text,
        )
    )


def attach_study(message: dict[str, Any], wind: dict[str, Any], result: dict[str, Any]) -> None:
    """Include the automatic step in the actual wind tool response, without a fake call."""
    facts = {
        k: result[k] for k in ("ok", "study_id", "data_cutoff", "message", "code") if k in result
    }
    facts["holdings"] = [row.get("holding_days") for row in result.get("results") or []]
    message.update(
        tool_message(message["tool_call_id"], message["name"], {"auto_study": facts, **wind})
    )


def _audit_text(wind: dict[str, Any]) -> str:
    text = f"因子 {wind['factor_id']} 风洞已通过。"
    coverage = wind.get("coverage") or {}
    if coverage.get("days"):
        text += f"本次校验覆盖 {coverage['start']} 至 {coverage['end']}，"
        text += f"共 {coverage['days']} 个交易日。"
    peer = wind.get("orthogonality") or {}
    if peer.get("high_collinearity") and peer.get("nearest_peer_id"):
        text += f"与已有因子 {peer['nearest_peer_id']} 高度相关，请留意信息重复。"
    return text


def verified_summary(cards: list[dict[str, Any]], *, stopped: bool = False) -> str:
    """Describe only the most recent completed factor operation."""
    if not cards:
        return ""
    study = cards[-1] if cards[-1].get("stage") == "study" else None
    wind = cards[-2] if study and len(cards) > 1 else cards[-1]
    if wind.get("stage") != "wind_tunnel" or wind.get("status_text") != "PASS":
        return ""
    text = _audit_text(wind)
    if stopped:
        return text + "按要求在风洞通过后停止。"
    if not study or study.get("factor_id") != wind.get("factor_id"):
        return ""
    if study.get("status") != "done" or not study.get("results"):
        return text + "IC 研究未完成，请查看结果卡片。"
    return text + "IC 研究已完成。" + _rank_means(study)


def _rank_means(study: dict[str, Any]) -> str:
    values = []
    for row in study["results"]:
        value = (row.get("rank_ic") or {}).get("mean")
        if isinstance(value, (float, int)) and row.get("holding_days"):
            values.append(f"{row['holding_days']} 日 {value:.4f}")
    return "各持有期的平均 Rank IC 为" + "、".join(values) + "。" if values else ""
