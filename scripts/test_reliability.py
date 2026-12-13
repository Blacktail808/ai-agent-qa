"""
Замер надёжности вывода API на выбранной модели.

Отправляет один и тот же диалог N раз и считает, сколько раз API вернул
валидный отчёт (HTTP 200), а сколько раз был вынужден отклонить ответ
модели (HTTP 502 — сработала валидация Pydantic).

Запуск (API должен быть запущен в другом терминале):
    python scripts/test_reliability.py        # 5 прогонов по умолчанию
    python scripts/test_reliability.py 10

Учтён лимит LiteLLM 5 запросов в минуту. По умолчанию сервис работает в режиме
декомпозиции (ANALYZE_DECOMPOSE=true), то есть один аудит - это три запроса к модели,
поэтому пауза между аудитами 60 секунд. Для быстрых прогонов выключите декомпозицию
в .env (ANALYZE_DECOMPOSE=false) и уменьшите паузу до 13 секунд.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import httpx

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
url = "http://localhost:8000/analyze_dialog"
payload = json.loads(Path("examples/sample_dialog.json").read_text(encoding="utf-8"))

ok, fail = 0, 0
latencies = []

for i in range(N):
    t0 = time.monotonic()
    try:
        r = httpx.post(url, json=payload, timeout=120)
    except httpx.HTTPError as error:
        print(f"{i + 1}: запрос не дошёл: {error}")
        fail += 1
        time.sleep(13)
        continue
    dt = time.monotonic() - t0
    latencies.append(dt)
    if r.status_code == 200:
        ok += 1
        print(f"{i + 1}: OK ({dt:.1f} c) overall_score={r.json().get('overall_score')}")
    else:
        fail += 1
        detail = str(r.json().get("detail", ""))[:120]
        print(f"{i + 1}: HTTP {r.status_code} ({dt:.1f} c) {detail}")
    time.sleep(60)  # лимит LiteLLM: 5 запросов в минуту, один аудит = 3 запроса

print(f"\nИтог: {ok}/{N} валидных отчётов, {fail}/{N} отклонено")
if latencies:
    print(f"Среднее время ответа: {statistics.mean(latencies):.1f} c")
