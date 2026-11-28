import json
import os
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Не знайдено GEMINI_API_KEY у файлі .env")

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-3.8-flash"

EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = EVIDENCE_DIR / "runs_log.jsonl"

LAYOUT_RULES = {
    "Візитка": "Ім'я/назва бренду, посада або сфера діяльності, телефон, соцмережі/сайт, адреса (якщо офлайн).",
    "Плакат": "Чіткий заголовок, дата/час або період акції, місце/адреса, ключова вигода, заклик до дії (CTA) / контакти.",
    "Наліпка": "Назва продукту/бренду, короткий слоган або склад/об'єм (якщо це товар), контакти/QR-посилання (за потреби).",
    "Сертифікат": "Назва (Подарунковий сертифікат), номінал або послуга, термін дії, умови використання, контакти/адреса закладу.",
    "Інструкція": "Назва продукту/процесу, послідовні кроки використання, застереження або умови зберігання, контакти підтримки.",
}


class Correction(BaseModel):
    original: str
    corrected: str
    reason: str


class ChecklistItem(BaseModel):
    field: str
    present: bool
    note: str


class LayoutBlocks(BaseModel):
    headline: str
    subheadline: str
    body: str
    contacts_or_cta: str


class LayoutAnalysis(BaseModel):
    blocks: LayoutBlocks
    corrections: list[Correction]
    checklist: list[ChecklistItem]
    warnings: list[str]


def analyze_layout_text(layout_type: str, raw_text: str):
    if not raw_text or not raw_text.strip():
        return "Вставте текст для перевірки.", "", "", "Очікування тексту..."

    start_time = time.time()
    mandatory_fields = LAYOUT_RULES.get(layout_type, "")

    prompt = f"""Ти — уважний коректор і помічник графічного дизайнера поліграфії.
Проаналізуй сирий текст від клієнта для макета типу «{layout_type}».

Обов'язкові поля для цього типу макета: {mandatory_fields}

Завдання:
1. Виправ усі орфографічні, пунктуаційні, граматичні помилки, описки та суржик, зберігаючи мову оригіналу.
2. НЕ вигадуй і НЕ змінюй номери телефонів, ціни, дати, адреси та власні назви брендів (якщо бачиш підозрілу описку в назві чи цифрах — додай це у warnings).
3. Розбий виправлений текст на готові блоки для верстки (headline, subheadline, body, contacts_or_cta). Якщо якогось блоку немає в тексті — залиш порожній рядок "".
4. Перерахуй усі конкретні виправлення в corrections.
5. Перевір наявність обов'язкових полів у checklist.

Сирий текст:
\"\"\"{raw_text.strip()}\"\"\"
"""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LayoutAnalysis,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        elapsed = round(time.time() - start_time, 2)
        data = LayoutAnalysis.model_validate_json(response.text)

        blocks_parts = []
        if data.blocks.headline:
            blocks_parts.append(f"ЗАГОЛОВОК:\n{data.blocks.headline}")
        if data.blocks.subheadline:
            blocks_parts.append(f"ПІДЗАГОЛОВОК:\n{data.blocks.subheadline}")
        if data.blocks.body:
            blocks_parts.append(f"ОСНОВНИЙ ТЕКСТ:\n{data.blocks.body}")
        if data.blocks.contacts_or_cta:
            blocks_parts.append(f"КОНТАКТИ / CTA:\n{data.blocks.contacts_or_cta}")
        formatted_blocks = "\n\n".join(blocks_parts) if blocks_parts else "Не вдалося виділити блоки."

        if data.corrections:
            corr_lines = [
                f"- ~~{c.original}~~ → **{c.corrected}** *(причина: {c.reason})*"
                for c in data.corrections
            ]
            corrections_md = "\n".join(corr_lines)
        else:
            corrections_md = "Помилок у тексті не знайдено."

        check_lines = [
            f"- {'✅' if item.present else '⚠️'} **{item.field}**: {item.note}"
            for item in data.checklist
        ]
        if data.warnings:
            check_lines.append("\n**Попередження для дизайнера:**")
            check_lines.extend([f"- {w}" for w in data.warnings])
        checklist_md = "\n".join(check_lines)

        log_entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "layout_type": layout_type,
            "elapsed_sec": elapsed,
            "input_chars": len(raw_text.strip()),
            "errors_found": len(data.corrections),
            "missing_fields": sum(1 for item in data.checklist if not item.present),
            "input_text": raw_text.strip(),
            "output": data.model_dump(),
        }
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        status = (
            f"Готово за {elapsed} сек | Знайдено помилок: {len(data.corrections)} | "
            f"Лог збережено в evidence/runs_log.jsonl"
        )
        return formatted_blocks, corrections_md, checklist_md, status

    except Exception as e:
        return "", "", "", f"Помилка API: {e}"


with gr.Blocks(title="AI-помічник для перевірки текстів макетів") as demo:
    gr.Markdown("## AI-помічник для перевірки та структурування текстів поліграфічних макетів")
    gr.Markdown("Оберіть тип макета, вставте сирий текст від клієнта — отримайте виправлені блоки для верстки, список помилок і чекліст обов'язкових полів.")

    with gr.Row():
        layout_input = gr.Dropdown(
            choices=list(LAYOUT_RULES.keys()),
            value="Візитка",
            label="Тип макета",
        )
    text_input = gr.Textbox(
        lines=7,
        placeholder="Вставте сюди сирий текст від клієнта або менеджера...",
        label="Сирий текст",
    )
    run_btn = gr.Button("Перевірити та структурувати", variant="primary")
    status_out = gr.Textbox(label="Статус", interactive=False)

    with gr.Row():
        blocks_out = gr.Textbox(
            lines=12,
            label="Готові блоки для копіювання на макет",
        )
        with gr.Column():
            corrections_out = gr.Markdown(label="Знайдені помилки")
            checklist_out = gr.Markdown(label="Чекліст обов'язкових полів")

    run_btn.click(
        fn=analyze_layout_text,
        inputs=[layout_input, text_input],
        outputs=[blocks_out, corrections_out, checklist_out, status_out],
    )

if __name__ == "__main__":
    demo.launch()