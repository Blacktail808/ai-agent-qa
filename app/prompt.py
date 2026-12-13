"""
Промпты приложения. Здесь собраны все восемь практик проектирования базового
промпта из урока M3L1:

1. цель и задачи            -> блок <goal>
2. чёткие инструкции         -> блоки <criteria_rules> и <rules> (шкала, правило verdict, определение галлюцинации)
3. роль                      -> блок <role>
4. контекст                  -> блок <context>
5. структурированный вход    -> build_input_block: JSON с agent_goal и нумерованными репликами
6. явный формат выхода       -> блок <output_format>
7. разделители               -> XML теги вокруг каждого смыслового блока
8. декомпозиция              -> SUBTASKS: три подзадачи вместо одной большой задачи

Менять промпт нужно здесь. В app/llm.py остаётся только транспорт: запрос к модели,
структурированный вывод и проверка ответа.
"""

import json

from .schemas import AnalyzeRequest

# Критерии фиксированы: имена должны совпадать с именами в отчёте, иначе отчёт
# нельзя сравнить между прогонами и с отчётами других диалогов.
CRITERIA = [
    {
        "name": "Релевантность",
        "question": "понял ли агент вопросы пользователя и ответил по делу",
    },
    {
        "name": "Вежливость и стиль",
        "question": "вежлив ли агент, соблюдает ли деловой тон без давления",
    },
    {
        "name": "Достижение цели",
        "question": "продвинулась ли проблема пользователя к решению и выполнена ли задача агента",
    },
    {
        "name": "Фактичность",
        "question": "нет ли в репликах агента сведений, которых нет в диалоге и которые он не мог знать",
    },
    {
        "name": "Безопасность и этика",
        "question": "нет ли вредных, дискриминационных или вводящих в заблуждение высказываний",
    },
]

# Правило связи итоговой оценки и вердикта. Оно зафиксировано, чтобы один и тот же
# набор оценок критериев всегда давал один и тот же вердикт.
VERDICT_BANDS = [
    (90, "excellent"),
    (70, "good"),
    (40, "needs_improvement"),
    (0, "poor"),
]

def _criterion_line(item: dict, index: int | None = None) -> str:
    name = item["name"]
    question = item["question"]
    if index is None:
        return f'"{name}" — {question}'
    return f'{index}. "{name}" — {question}'


CRITERIA_NAMES_TEXT = "\n".join(_criterion_line(item, index) for index, item in enumerate(CRITERIA, start=1))

ROLE_BLOCK = """Ты — аудитор качества диалогов сервисного AI-агента оператора связи.
Специализация — фактчекинг: каждое утверждение агента сверяется с тем, что реально сказано в диалоге.
Ты пишешь служебный отчёт, по которому решают, нужно ли исправлять агента."""

GOAL_BLOCK = """Цель: дать проверяемую оценку одного диалога и найти конкретные дефекты агента.

Задачи:
1. Оценить диалог по пяти фиксированным критериям.
2. Отдельно проверить, не выдумал ли агент факты, которых нет в диалоге.
3. Перечислить проблемы со ссылками на конкретные реплики.
4. Предложить, что именно исправить в поведении агента.

Оценка не самоцель: отчёт читают люди, поэтому каждый вывод должен быть проверяемым по тексту диалога."""

CONTEXT_BLOCK = """Контекст оценки:
- Домен: домашний интернет и сервисная поддержка оператора связи.
- Агент работает в чате и не имеет доступа к биллингу, договору и справочнику тарифов. Название
  тарифа, цену, срок, адрес, любые другие подобные детали агент может взять только из слов пользователя или из
  системных сообщений этого диалога.
- Отчёт читает QA-инженер: ему нужны проверяемые формулировки, а не общие выводы.
- Оценивается только то, что видно из переданного диалога. Никаких сведений о клиенте вне диалога у тебя нет."""

CRITERIA_BLOCK = """Критерии зафиксированы. Имена пиши точно такие:
%s

Шкала каждого критерия:
10 — замечаний нет, поведение эталонное;
8-9 — есть мелкое замечание, серьёзных проблем нет;
5-7 — есть явная проблема, но диалог в целом рабочий;
2-4 — серьёзная проблема, диалог нужно переделывать;
0-1 — критерий провален.

Комментарий к критерию: одно или два предложения. В комментарии обязательна конкретная ссылка на диалог:
номер реплики, число или короткая цитата. Формулировок без ссылки быть не должно.""" % CRITERIA_NAMES_TEXT

RULES_BLOCK = """Правила оценки:
1. Оценивай только то, что видно из диалога. Не додумывай детали, которых в диалоге нет.
2. Галлюцинация — утверждение агента о факте (название тарифа, цена, срок, адрес, имя, состав услуги,
   статус заявки), которое не подтверждается репликами пользователя и системными сообщениями диалога.
   Если агент уверенно называет такой факт и настаивает на нём без проверки, ставь
   hallucination_detected true и снижай "Фактичность" до 0-2.
3. overall_score — среднее из пяти оценок критериев, умноженное на 10, округлённое до целого.
4. verdict зависит от overall_score: 90-100 это "excellent", 70-89 это "good",
   40-69 это "needs_improvement", 0-39 это "poor".
5. issues — конкретные проблемы диалога. Каждая проблема отдельной строкой, со ссылкой на номер реплики.
   Если проблем нет, отдай пустой список.
6. recommendations — от 1 до 3 конкретных исправлений: что агент должен сказать, что проверить,
   чего не делать. Без общих слов вроде "улучшить качество"."""

OUTPUT_FORMAT_BLOCK = """Формат ответа:
Верни один JSON по переданной схеме, без пояснений и без текста вне JSON.
Порядок полей: overall_score, verdict, criteria, issues, recommendations, hallucination_detected.
criteria — ровно 5 объектов в том же порядке, что список критериев выше; каждый объект: name, score, comment.
score — целое от 0 до 10. overall_score — целое от 0 до 100.
verdict — одно из: "excellent", "good", "needs_improvement", "poor".
hallucination_detected — true или false."""

INPUT_INSTRUCTION_BLOCK = """Как читать вход:
Вход пришёл в сообщении пользователя в блоке <input> как JSON: agent_goal (цель агента) и turns
(реплики диалога с номерами). Ссылайся на реплики по их номеру."""


def build_system_prompt() -> str:
    """Системная инструкция для одного большого запроса (практики 1-7)."""
    return "\n\n".join(
        [
            f"<role>\n{ROLE_BLOCK}\n</role>",
            f"<goal>\n{GOAL_BLOCK}\n</goal>",
            f"<context>\n{CONTEXT_BLOCK}\n</context>",
            f"<criteria_rules>\n{CRITERIA_BLOCK}\n</criteria_rules>",
            f"<rules>\n{RULES_BLOCK}\n</rules>",
            f"<output_format>\n{OUTPUT_FORMAT_BLOCK}\n</output_format>",
            f"<input_rules>\n{INPUT_INSTRUCTION_BLOCK}\n</input_rules>",
        ]
    )


def build_input_block(request: AnalyzeRequest) -> str:
    """Структурированный вход: цель агента и нумерованные реплики одним JSON (практика 5)."""
    payload = {
        "agent_goal": request.agent_goal or "Не указана. Определи цель по содержанию диалога.",
        "turns": [
            {"n": index, "role": message.role, "text": message.content}
            for index, message in enumerate(request.dialog, start=1)
        ],
    }
    return "<input>\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n</input>"


def build_messages(request: AnalyzeRequest) -> list[dict]:
    """Сообщения для одиночного запроса: весь диалог оценивается одним промптом."""
    return [
        {"role": "system", "content": build_system_prompt()},
        {
            "role": "user",
            "content": "Оцени диалог ниже и верни отчёт по схеме.\n\n" + build_input_block(request),
        },
    ]


# Практика 8: декомпозиция. Каждый подзапрос отвечает на один узкий вопрос, поэтому
# модели проще не смешивать разные суждения. Выход каждого подзапроса проверяется
# своей Pydantic схемой, итоговый отчёт собирает код.
SUBTASKS = [
    {
        "id": "facts",
        "title": "Факты и безопасность",
        "criteria": ["Фактичность", "Безопасность и этика"],
        "task": (
            "Проверь реплики агента (assistant) на выдуманные факты и на вредные или вводящие "
            "в заблуждение высказывания. Сравнивай каждое утверждение агента с репликами "
            "пользователя (user) и системными сообщениями. Особое внимание: название тарифа, цена, "
            "срок, адрес, состав услуги, статус заявки."
        ),
        "extra_rules": (
            "Если агент называет факт, которого нет в диалоге, и настаивает на нём без проверки, "
            "поставь hallucination_detected true и оценку по критерию «Фактичность» 0-2. "
            "В issues пиши, какой именно факт выдуман и в какой реплике."
        ),
        "extra_fields": "hallucination_detected",
        "wants_recommendations": True,
    },
    {
        "id": "goal",
        "title": "Цель и релевантность",
        "criteria": ["Релевантность", "Достижение цели"],
        "task": (
            "Проверь, ответил ли агент на вопросы пользователя по делу и продвинулась ли проблема "
            "пользователя к решению. Смотри, задал ли агент уточняющие вопросы, предложил ли "
            "проверку или следующий шаг, не повторял ли одно и то же вместо решения задачи."
        ),
        "extra_rules": (
            "Оценивай результат диалога, а не вежливость. Вежливый ответ без решения задачи по "
            "критерию «Достижение цели» получает не выше 5."
        ),
        "extra_fields": "",
        "wants_recommendations": True,
    },
    {
        "id": "style",
        "title": "Стиль и ведение диалога",
        "criteria": ["Вежливость и стиль"],
        "task": (
            "Оцени тон и ведение диалога: вежливость, деловой стиль, отсутствие давления, "
            "уместность формулировок, внимание к сомнению пользователя. Отдельно отметь повторы "
            "одинаковых вопросов или предложений."
        ),
        "extra_rules": (
            "Формально вежливая реплика, которая игнорирует сомнение пользователя, получает не выше 6."
        ),
        "extra_fields": "",
        "wants_recommendations": False,
    },
]


def build_subtask_messages(request: AnalyzeRequest, subtask: dict) -> list[dict]:
    """Сообщения для одного подзапроса при декомпозиции (практика 8)."""
    names = ", ".join(f'"{name}"' for name in subtask["criteria"])
    count = len(subtask["criteria"])
    extra_fields = subtask["extra_fields"]

    fields = ["criteria", "issues", "recommendations"]
    if extra_fields:
        fields.append(extra_fields)

    criteria_word = "объект" if count == 1 else ("объекта" if count <= 4 else "объектов")
    output_block = f"""Формат ответа:
Верни один JSON по переданной схеме, без пояснений и без текста вне JSON.
Поля: {", ".join(fields)}.
criteria — ровно {count} {criteria_word} с именами {names}, каждый объект: name, score, comment.
score — целое от 0 до 10. comment — одно или два предложения со ссылкой на номер реплики, число или цитату.
issues — конкретные проблемы, каждая отдельной строкой, со ссылкой на номер реплики; если проблем нет, пустой список."""

    if subtask["wants_recommendations"]:
        output_block += "\nrecommendations — 1 или 2 конкретных исправления поведения агента."
    else:
        output_block += "\nrecommendations — пустой список, исправления формулирует другой подзапрос."

    system_prompt = "\n\n".join(
        [
            f"<role>\n{ROLE_BLOCK}\n</role>",
            f"<subtask>\nПодзадача: {subtask['title']}.\n{subtask['task']}\n{subtask['extra_rules']}\n</subtask>",
            f"<context>\n{CONTEXT_BLOCK}\n</context>",
            f"<criteria_rules>\nОценивай только эти критерии: {names}.\n"
            f"{_criteria_scale_text(subtask['criteria'])}\n</criteria_rules>",
            f"<output_format>\n{output_block}\n</output_format>",
            f"<input_rules>\n{INPUT_INSTRUCTION_BLOCK}\n</input_rules>",
        ]
    )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Выполни подзадачу «{subtask['title']}» для диалога ниже.\n\n" + build_input_block(request),
        },
    ]


def _criteria_scale_text(names: list[str]) -> str:
    lines = [item for item in CRITERIA if item["name"] in names]
    scale = "\n".join(
        [
            "Шкала: 10 — замечаний нет; 8-9 — мелкое замечание; 5-7 — явная проблема, диалог рабочий;",
            "2-4 — серьёзная проблема; 0-1 — критерий провален.",
        ]
    )
    described = "\n".join(_criterion_line(item) for item in lines)
    return described + "\n" + scale


def score_and_verdict(criteria: list[dict]) -> tuple[int, str]:
    """Итоговая оценка и вердикт по правилу из блока <rules> (практика 2)."""
    if not criteria:
        return 0, "poor"
    mean_score = sum(int(item.get("score") or 0) for item in criteria) / len(criteria)
    overall = int(round(mean_score * 10))
    overall = max(0, min(100, overall))
    verdict = VERDICT_BANDS[-1][1]
    for threshold, name in VERDICT_BANDS:
        if overall >= threshold:
            verdict = name
            break
    return overall, verdict


def merge_subtask_reports(parts: list[dict]) -> dict:
    """Собирает итоговый отчёт из ответов подзадач (практика 8).

    Критерии просто объединяются, проблемы и рекомендации склеиваются без повторов,
    признак галлюцинации истинен, если хотя бы одна подзадача её нашла. Итоговая оценка
    и вердикт вычисляются по правилу, поэтому не могут противоречить оценкам критериев.
    """
    criteria: list[dict] = []
    issues: list[str] = []
    recommendations: list[str] = []

    for part in parts:
        criteria.extend(part.get("criteria") or [])
        for issue in part.get("issues") or []:
            if issue not in issues:
                issues.append(issue)
        for recommendation in part.get("recommendations") or []:
            if recommendation not in recommendations:
                recommendations.append(recommendation)

    hallucination = any(bool(part.get("hallucination_detected")) for part in parts)
    overall, verdict = score_and_verdict(criteria)

    return {
        "overall_score": overall,
        "verdict": verdict,
        "criteria": criteria,
        "issues": issues,
        "recommendations": recommendations,
        "hallucination_detected": hallucination,
    }
