"""
Общение с LLM через OpenAI-совместимый API.

«OpenAI-совместимый API» означает: многие разные сервисы (Ollama, vLLM,
OpenRouter, Yandex Cloud, сама OpenAI) говорят на одном «языке» — принимают
одинаковые запросы и возвращают одинаковые ответы, как API OpenAI.
Поэтому одна библиотека (openai) работает с любым из них: достаточно
поменять базовый URL, ключ и название модели в настройках.

Текст промпта лежит в app/prompt.py (там все восемь практик проектирования
базового промпта). Здесь остаётся только транспорт:
1) собрать сообщения и JSON-схему;
2) отправить запрос (строгий структурированный вывод, при отказе схемы - просто JSON);
3) проверить ответ через Pydantic.

Два режима оценки (настройка ANALYZE_DECOMPOSE):
- ANALYZE_DECOMPOSE=true (по умолчанию): практика 8, декомпозиция. Диалог оценивают
  три подзапроса (факты и безопасность, цель и релевантность, стиль), каждый по своей
  схеме, итог собирает код. Точнее и стабильнее, но это три запроса к модели на один аудит.
- ANALYZE_DECOMPOSE=false: один запрос со всем набором инструкций. Дешевле по запросам,
  удобно при лимите 5 запросов в минуту.
Если ответ подзадачи не проходит её схему, запрос автоматически повторяется в одиночном режиме.
"""

import asyncio
import json
import logging
from typing import Type

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel

from .config import settings
from .prompt import (
    SUBTASKS,
    build_messages,
    build_subtask_messages,
    merge_subtask_reports,
    score_and_verdict,
)
from .schemas import AnalyzeRequest, AnalyzeResult, SubtaskReport, SubtaskReportFacts

logger = logging.getLogger(__name__)

# Сколько токенов разрешаем модели на ответ.
SINGLE_MAX_TOKENS = 1500
SUBTASK_MAX_TOKENS = 800

# Насколько оценка модели может расходиться с правилом "среднее по критериям * 10".
SCORE_TOLERANCE = 5


class LLMUnavailableError(RuntimeError):
    """Модель недоступна: сервер не запущен, нет сети, неверный URL или ключ."""


class LLMResponseError(RuntimeError):
    """Модель вернула данные, которые не подходят под требуемую JSON-схему."""


def _make_schema_strict(schema: dict) -> dict:
    """Подгоняет схему Pydantic под строгий структурированный вывод:
    все поля обязательны, лишних полей быть не должно (требование многих бэкендов)."""
    schema = dict(schema)

    if "properties" in schema or schema.get("type") == "object":
        schema["additionalProperties"] = False
        schema["properties"] = {
            key: _make_schema_strict(value)
            for key, value in schema.get("properties", {}).items()
        }
        schema["required"] = list(schema.get("properties", {}).keys())

    if "items" in schema:
        schema["items"] = _make_schema_strict(schema["items"])

    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            schema[key] = [_make_schema_strict(item) for item in schema[key]]

    return schema


def _inline_refs(schema, defs: dict):
    """Заменяет ссылки ($ref) на сами определения, чтобы схема подходила
    и более простым бэкендам (например, Ollama)."""
    if isinstance(schema, dict):
        if "$ref" in schema:
            name = schema["$ref"].split("/")[-1]
            return _inline_refs(defs.get(name, {}), defs)
        return {
            key: _inline_refs(value, defs)
            for key, value in schema.items()
            if key != "$defs"
        }
    if isinstance(schema, list):
        return [_inline_refs(item, defs) for item in schema]
    return schema


def build_response_format(model: Type[BaseModel] = AnalyzeResult, name: str = "dialog_quality_report") -> dict:
    """Строит «бланк» структурированного вывода по Pydantic модели."""
    raw_schema = model.model_json_schema()
    defs = raw_schema.pop("$defs", {})
    schema = _make_schema_strict(_inline_refs(raw_schema, defs))
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


def _subtask_schema(subtask: dict) -> Type[BaseModel]:
    """Схема ответа подзадачи: с признаком галлюцинации или без него."""
    if subtask["extra_fields"] == "hallucination_detected":
        return SubtaskReportFacts
    return SubtaskReport


def _is_rate_limit(error: BaseException) -> bool:
    """Похожа ли ошибка на ограничение частоты запросов (429)."""
    text = str(error).lower()
    return "rate limit" in text or "429" in text or "throttling" in text


async def _complete(client: AsyncOpenAI, messages: list[dict], model: Type[BaseModel],
                    schema_name: str, temperature: float, max_tokens: int,
                    rate_limit_retries: int | None = None) -> str:
    """Один запрос к модели. Возвращает содержимое ответа как текст JSON.

    При отказе по лимиту частоты (429) делается ограниченное число повторных попыток
    с паузой: у курсовых ключей лимит в 5 запросов в минуту, и короткая пауза обычно
    решает проблему. Число попыток и пауза берутся из настроек.
    """
    retries = settings.analyze_rate_limit_retries if rate_limit_retries is None else rate_limit_retries
    pause = settings.analyze_rate_limit_pause

    for attempt in range(retries + 1):
        try:
            return await _complete_once(client, messages, model, schema_name, temperature, max_tokens)
        except LLMUnavailableError as error:
            if attempt < retries and _is_rate_limit(error):
                logger.warning("лимит частоты запросов, пауза %.0f с и повтор (%s из %s)",
                               pause, attempt + 1, retries)
                await asyncio.sleep(pause)
                continue
            raise

    raise LLMUnavailableError("Не удалось получить ответ модели в пределах лимита частоты запросов.")


async def _complete_once(client: AsyncOpenAI, messages: list[dict], model: Type[BaseModel],
                         schema_name: str, temperature: float, max_tokens: int) -> str:
    try:
        try:
            # Попытка 1: строгий структурированный вывод по JSON-схеме.
            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=build_response_format(model, schema_name),
            )
        except APIStatusError as first_error:
            # Лимит частоты запросов повторной попыткой не обходится: второй запрос
            # упрётся в тот же лимит. Сообщаем понятную причину вместо повторного запроса.
            if _is_rate_limit(first_error):
                raise LLMUnavailableError(
                    "LLM-сервер ограничил частоту запросов (429). Подождите и повторите: "
                    "у ключа лимит запросов в минуту, а декомпозированный аудит делает три "
                    "запроса подряд."
                ) from first_error
            # Некоторые бэкенды не поддерживают строгий json_schema.
            # Запасной вариант: просим просто JSON и проверяем сами через Pydantic.
            try:
                response = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
            except APIStatusError:
                raise LLMUnavailableError(
                    f"LLM-сервер отклонил запрос: {first_error}. "
                    "Проверьте LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в файле .env."
                ) from first_error

    except (APIConnectionError, APITimeoutError) as error:
        raise LLMUnavailableError(
            f"Не удалось подключиться к LLM по адресу {settings.llm_base_url}. "
            "Запущен ли сервер модели (например, `ollama serve`) и верен ли адрес?"
        ) from error

    content = response.choices[0].message.content if response.choices else None
    if not content:
        raise LLMResponseError("Модель вернула пустой ответ.")
    return content


def _enforce_report_contract(report: AnalyzeResult) -> AnalyzeResult:
    """Проверяет, что отчёт не противоречит правилу из блока <rules>.

    Вердикт всегда вычисляется по итоговой оценке. Итоговая оценка модели остаётся,
    если она не расходится со средним по критериям больше чем на SCORE_TOLERANCE баллов.
    """
    criteria = [item.model_dump() for item in report.criteria]
    expected_score, expected_verdict = score_and_verdict(criteria)

    overall = report.overall_score
    if abs(overall - expected_score) > SCORE_TOLERANCE:
        logger.warning(
            "оценка модели %s расходится с правилом (%s), беру значение по правилу",
            overall,
            expected_score,
        )
        overall = expected_score

    if report.verdict != expected_verdict:
        logger.warning(
            "вердикт модели %s не соответствует оценке %s, беру %s",
            report.verdict,
            overall,
            expected_verdict,
        )

    return AnalyzeResult(
        overall_score=overall,
        verdict=expected_verdict,
        criteria=report.criteria,
        issues=report.issues,
        recommendations=report.recommendations,
        hallucination_detected=report.hallucination_detected,
    )


async def _analyze_single(client: AsyncOpenAI, request: AnalyzeRequest, temperature: float) -> AnalyzeResult:
    """Одиночный запрос: весь диалог оценивается одним промптом."""
    content = await _complete(
        client,
        build_messages(request),
        AnalyzeResult,
        "dialog_quality_report",
        temperature,
        SINGLE_MAX_TOKENS,
    )

    try:
        # Финальная гарантия валидности: ответ должен строго соответствовать AnalyzeResult.
        report = AnalyzeResult.model_validate_json(content)
    except ValueError as error:
        raise LLMResponseError(f"Модель вернула JSON, не соответствующий схеме: {error}") from error

    return _enforce_report_contract(report)


async def _analyze_subtask(client: AsyncOpenAI, request: AnalyzeRequest, subtask: dict,
                           temperature: float) -> dict:
    """Один подзапрос при декомпозиции (практика 8)."""
    schema_model = _subtask_schema(subtask)
    content = await _complete(
        client,
        build_subtask_messages(request, subtask),
        schema_model,
        f"subtask_{subtask['id']}",
        temperature,
        SUBTASK_MAX_TOKENS,
    )

    try:
        return schema_model.model_validate_json(content).model_dump()
    except ValueError as error:
        raise LLMResponseError(
            f"Подзадача «{subtask['title']}» вернула JSON, не соответствующий схеме: {error}"
        ) from error


async def _analyze_decomposed(client: AsyncOpenAI, request: AnalyzeRequest, temperature: float) -> AnalyzeResult:
    """Декомпозиция: три узких подзапроса вместо одной большой задачи, итог собирает код."""
    # Подзапросы идут по очереди, а не параллельно: при лимите 5 запросов в минуту
    # три одновременных запроса упираются в лимит чаще, чем три запроса с паузами,
    # а один отклонённый запрос уже израсходовал часть лимита.
    parts = []
    for index, subtask in enumerate(SUBTASKS):
        if index and settings.analyze_subtask_pause > 0:
            await asyncio.sleep(settings.analyze_subtask_pause)
        parts.append(await _analyze_subtask(client, request, subtask, temperature))

    merged = merge_subtask_reports(list(parts))
    try:
        return AnalyzeResult.model_validate(merged)
    except ValueError as error:
        raise LLMResponseError(f"Собранный из подзадач отчёт не соответствует схеме: {error}") from error


async def analyze_dialog_quality(request: AnalyzeRequest) -> AnalyzeResult:
    """Отправляет диалог в LLM и возвращает проверенный отчёт о качестве."""
    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_seconds,
    )

    # Температура берётся из запроса, а если её не указали — из настроек.
    temperature = request.temperature if request.temperature is not None else settings.llm_temperature

    if settings.analyze_decompose:
        try:
            return await _analyze_decomposed(client, request, temperature)
        except LLMResponseError as error:
            logger.warning("декомпозиция не удалась (%s), повторяю запрос одним промптом", error)

    return await _analyze_single(client, request, temperature)
