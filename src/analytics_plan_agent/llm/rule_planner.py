"""Deterministic bilingual parser for the supported descriptive questions."""

import calendar
import json
import re
from datetime import date, timedelta
from typing import Any, Literal

from ..domain.models import (
    AnalysisPlan,
    DateRange,
    DimensionId,
    MetricId,
    PlanFilter,
    SortSpec,
)
from .base import PlannerInput, PlannerResult, normalize

METRICS = {
    MetricId.AVG_ORDER_VALUE: r"average order value|avg order value|\baov\b|平均取引額|平均注文額|客単価",
    MetricId.SPEND_PER_USER: r"spend per user|一人当たりの?利用金額|利用者あたりの?利用金額",
    MetricId.TXNS_PER_USER: r"(?:transactions|txns) per user|利用者あたりの?件数",
    MetricId.CONVERSION_RATE: r"conversion(?: rate)?|\bcvr\b|コンバージョン率|転換率",
    MetricId.GROSS_VOLUME: r"(?:gross )?volume|\bgmv\b|売上|利用金額",
    MetricId.TRANSACTIONS: r"transactions?|\btxns\b|取引件数|件数",
    MetricId.UNIQUE_USERS: r"unique users?|\buu\b|利用者数|ユーザー数",
    MetricId.SESSIONS: r"sessions?|traffic|トラフィック|セッション",
}
DIMENSIONS = {
    DimensionId.MONTH: r"monthly|by month|月次|月別",
    DimensionId.WEEK: r"weekly|by week|週次|週別",
    DimensionId.CHANNEL: r"channels?|チャネル別|チャンネル別",
    DimensionId.MERCHANT_CATEGORY: r"(?:merchant )?categor(?:y|ies)|カテゴリ別|業種別",
    DimensionId.MERCHANT_TIER: r"merchant tiers?|加盟店規模別",
    DimensionId.USER_TIER: r"user tiers?|利用者ランク別|ユーザー層別",
    DimensionId.PAYMENT_METHOD: r"payment methods?|決済方法別|支払方法別",
    DimensionId.REGION: r"regions?|地域別",
}
VALUE_ALIASES = {
    "online": "オンライン",
    "in_store": "店頭",
    "in_app": "アプリ内",
    "cross_border": "越境",
    "domestic": "国内",
    "card": "カード",
}

DATE_PATTERN = re.compile(
    r"(?P<day>\d{4}-\d{2}-\d{2})|(?P<quarter>q[1-4]\s+\d{4}|\d{4}年\s*q[1-4])|"
    r"(?P<half>h[12]\s+\d{4})|(?P<month>\d{4}[-年]\d{1,2}月?)|"
    r"(?P<recent>last\s+(?:\d+\s+)?months?\b|先月|直近\s*\d+\s*(?:か|カ|ヶ|ケ)月)"
)
UNSUPPORTED = re.compile(
    r"caus(?:e[ds]?|ality|al effect)|prove that|forecast|predict|machine learning|"
    r"(?:explore|show|examine) everything|individual (?:merchant|user)|"
    r"(?:single|specific) (?:merchant|user)|予測|因果|すべてのデータ|個別の?(?:加盟店|利用者)"
)


def _shift(value: date, months: int) -> date:
    year, month_index = divmod(value.year * 12 + value.month - 1 + months, 12)
    month = month_index + 1
    return date(year, month, min(value.day, calendar.monthrange(year, month)[1]))


def _periods(text: str, as_of: date) -> list[DateRange]:
    result = []
    for match in DATE_PATTERN.finditer(text):
        term = match.group()
        if match.lastgroup == "day":
            start = date.fromisoformat(term)
            end = start + timedelta(days=1)
        elif match.lastgroup == "recent":
            amount = re.search(r"\d+", term)
            count = int(amount.group()) if amount else 1
            end = as_of.replace(day=1)
            start = _shift(end, -count)
        else:
            digits = [int(x) for x in re.findall(r"\d+", term)]
            if match.lastgroup == "month":
                year, month = digits
                span = 1
            else:
                year = max(digits)
                span = 3 if match.lastgroup == "quarter" else 6
                month = 1 + (min(digits) - 1) * span
            start = date(year, month, 1)
            end = _shift(start, span)
        result.append(DateRange(start=start, end_exclusive=end))
    return result


def _metric_ids(text: str) -> list[MetricId]:
    # Mask a derived phrase before examining its component words.
    found = []
    for metric, pattern in METRICS.items():
        if match := re.search(pattern, text):
            found.append((match.start(), metric))
            text = re.sub(pattern, lambda m: " " * len(m.group()), text)
    return [metric for _, metric in sorted(found)]


def _filters(text: str, dimensions: dict[str, Any]) -> list[PlanFilter]:
    filters = []
    for name, definition in dimensions.items():
        found = []
        for value in definition["allowed_values"]:
            english = re.escape(value.casefold()).replace("_", r"[-_ ]")
            pattern = rf"(?<![a-z]){english}(?![a-z])"
            if value in VALUE_ALIASES:
                pattern += "|" + VALUE_ALIASES[value]
            if match := re.search(pattern, text):
                found.append((match.start(), value))
        if found:
            found.sort()
            prefix = text[: found[0][0]]
            negative = (
                re.search(r"(?:except|excluding|without|not)\s*$", prefix)
                or "を除" in text
            )
            operator: Literal["eq", "in", "not_in"] = (
                "not_in" if negative else ("in" if len(found) > 1 else "eq")
            )
            filters.append(
                PlanFilter(
                    dimension=DimensionId(name),
                    operator=operator,
                    values=[value for _, value in found],
                )
            )
    return filters


def _draft(**fields: Any) -> AnalysisPlan:
    defaults: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "ready",
        "intent": None,
        "metrics": [],
        "dimensions": [],
        "primary_period": None,
        "comparison_period": None,
        "filters": [],
        "sort": None,
        "top_n": None,
        "clarification_question": None,
        "clarification_options": [],
        "unsupported_reason": None,
        "interpretation_note": "Resolved against the synthetic catalog.",
    }
    return AnalysisPlan.model_validate(defaults | fields)


QUESTIONS = {
    "period": ("Which period should I analyze?", "どの期間を分析しますか?"),
    "metric": ("Which metric should I measure?", "どの指標を分析しますか?"),
    "reference": ("Which comparison period should I use?", "どの期間と比較しますか?"),
}


def _clarify(kind: str, locale: str, context: dict[str, Any]) -> AnalysisPlan:
    ja = int(locale == "ja")
    if kind == "metric":
        options = (
            ["売上", "件数", "利用者数"]
            if ja
            else ["Gross volume", "Transactions", "Unique users"]
        )
    elif kind == "reference":
        options = ["前年同期", "前月"] if ja else ["Year over year", "Month over month"]
    else:
        options = [context["earliest_date"][:7], context["latest_date"][:7]]
    return _draft(
        status="needs_clarification",
        clarification_question=QUESTIONS[kind][ja],
        clarification_options=options,
    )


def _infer(request: PlannerInput) -> AnalysisPlan:
    context = json.loads(request.semantic_context_json)
    turns = [normalize(request.sanitized_question)]
    for question, answer in request.clarification_history:
        if question in (
            *QUESTIONS["period"],
            "Which period?",
            "Which available period?",
        ):
            turns = [DATE_PATTERN.sub("", turn) for turn in turns]
        turns.append(normalize(answer))
    text = " ".join(turns)
    metrics = _metric_ids(text)
    dims = sorted(
        (
            (m.start(), d)
            for d, pattern in DIMENSIONS.items()
            if (m := re.search(pattern, text))
        )
    )
    dimensions = [d for _, d in dims]
    filters = _filters(text, context["dimensions"])
    if UNSUPPORTED.search(text) or (
        {MetricId.SESSIONS, MetricId.CONVERSION_RATE}.intersection(metrics)
        and DimensionId.PAYMENT_METHOD in {*dimensions, *(f.dimension for f in filters)}
    ):
        return _draft(
            status="unsupported",
            unsupported_reason=(
                "集計可能な過去の指標と対応する区分を指定してください。"
                if request.locale == "ja"
                else "Choose a historical aggregate and a compatible segment."
            ),
        )
    if not metrics:
        return _clarify("metric", request.locale, context)
    try:
        periods = _periods(text, request.as_of_date)
    except (ValueError, OverflowError):
        periods = []
    if not periods:
        return _clarify("period", request.locale, context)
    primary = periods[0]
    reference = periods[1] if len(periods) == 2 else None
    if not reference:
        offset = 0
        if re.search(
            r"\byoy\b|year[- ]over[- ]year|same month last year|前年同期", text
        ):
            offset = -12
        elif re.search(r"\bmom\b|month[- ]over[- ]month|previous month|前月", text):
            offset = -1
        if offset:
            try:
                reference = DateRange(
                    start=_shift(primary.start, offset),
                    end_exclusive=_shift(primary.end_exclusive, offset),
                )
            except (ValueError, OverflowError):
                return _clarify("period", request.locale, context)
        elif re.search(r"compar|versus|\bvs\b|baseline|比較", text):
            return _clarify("reference", request.locale, context)
    earliest = date.fromisoformat(context["earliest_date"])
    end = date.fromisoformat(context["latest_date"]) + timedelta(days=1)
    if len(periods) > 2 or any(
        not earliest <= p.start < p.end_exclusive <= end
        or (p.end_exclusive - p.start).days > 731
        for p in [primary, reference]
        if p
    ):
        return _clarify("period", request.locale, context)
    if (
        reference
        and reference.start < primary.end_exclusive
        and primary.start < reference.end_exclusive
    ):
        return _clarify("reference", request.locale, context)
    if reference:
        intent = "period_compare"
    elif {DimensionId.MONTH, DimensionId.WEEK}.intersection(dimensions):
        intent = "trend"
    else:
        intent = "breakdown" if dimensions else "summary"
    top = re.search(r"(?:top|上位)\s*(\d+)", text)
    return _draft(
        intent=intent,
        metrics=metrics,
        dimensions=dimensions,
        filters=filters,
        primary_period=primary,
        comparison_period=reference,
        top_n=int(top.group(1)) if top else None,
        sort=SortSpec(metric=metrics[0], direction="desc") if top else None,
    )


class RuleBasedPlanner:
    planner_id = "rule"

    def generate_plan(self, request: PlannerInput) -> PlannerResult:
        return PlannerResult(
            plan=_infer(request),
            planner_id=self.planner_id,
            prompt_version="1.0",
            latency_ms=0,
        )
