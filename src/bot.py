"""Vika Lite — простой Telegram-бот, который принимает задачи текстом и голосом
и выполняет их через Claude Code (headless-режим).

Архитектура сознательно минимальная:
  Telegram (long polling) -> распознавание голоса (faster-whisper, если голосовое)
                          -> Claude Code (`claude -p`, один процесс на задачу)
                          -> ответ в чат (reply на исходное сообщение).

Запуск:  python src/bot.py   (перед этим: копировать .env.example -> .env)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent


def load_env():
    """Читает .env рядом с проектом (значения не должны попадать в git)."""
    env = {}
    path = BASE_DIR / ".env"
    if not path.exists():
        sys.exit("Нет файла .env — скопируйте .env.example и заполните BOT_TOKEN.")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip()
    return env


class Telegram:
    """Минимальный клиент Telegram Bot API: только то, что нужно боту."""

    def __init__(self, token):
        self.api = f"https://api.telegram.org/bot{token}"
        self.file_api = f"https://api.telegram.org/file/bot{token}"

    def call(self, method, **params):
        r = requests.post(f"{self.api}/{method}", json=params, timeout=60)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"{method}: {data.get('description')}")
        return data["result"]

    def send(self, chat_id, text, reply_to=None):
        return self.call(
            "sendMessage", chat_id=chat_id, text=text[:4000],
            reply_to_message_id=reply_to,
        )

    def download(self, file_id, dest):
        path = self.call("getFile", file_id=file_id)["file_path"]
        r = requests.get(f"{self.file_api}/{path}", timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
        if dest.stat().st_size < 1000:
            raise RuntimeError(f"файл скачался подозрительно маленьким "
                               f"({dest.stat().st_size} байт) — ответ Telegram: "
                               f"{r.content[:100]}")
        return dest


class DedupeLedger:
    """Журнал обработанных сообщений: при перезапуске бот не выполняет задачу дважды."""

    def __init__(self, path):
        self.path = path
        self.done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    self.done.add(json.loads(line)["update_id"])
                except (ValueError, KeyError):
                    continue

    def seen(self, update_id):
        return update_id in self.done

    def mark(self, update_id, status):
        self.done.add(update_id)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "update_id": update_id,
                                "status": status}, ensure_ascii=False) + "\n")


class WhisperASR:
    """Распознавание голосовых. Модель загружается лениво — только при первом голосовом."""

    def __init__(self, model_name):
        self.model_name = model_name
        self._model = None

    def transcribe(self, ogg_path):
        # Telegram присылает OGG/Opus — конвертируем в WAV средствами faster-whisper.
        from faster_whisper import WhisperModel
        if self._model is None:
            print("[asr] загружаю модель", self.model_name)
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        segments, _ = self._model.transcribe(str(ogg_path), language="ru")
        return " ".join(s.text.strip() for s in segments).strip()


SYSTEM_PROMPT = (
    "Ты — Telegram-бот-помощник «Вика» для одного пользователя. Ты отвечаешь "
    "в Telegram-чате. Оформляй ответ как обычное личное сообщение: "
    "без markdown-разметки (звёздочек, решёток, заголовков), без упоминания "
    "файлов, папок, моделей и технических деталей своей работы."
)


def run_claude(task_text, work_dir, cfg, timeout=600):
    """Выполняет задачу через Claude Code headless, возвращает текстовый ответ.

    Claude вызывается стандартным headless-приглашением (`claude -p`).
    Необязательные параметры из .env позволяют направить Claude на другой
    совместимый endpoint и/или модель (ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY,
    CLAUDE_MODEL) — так бот работает и с обычной подпиской, и с прокси.
    """
    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("claude не найден в PATH — установите Claude Code")
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    argv = [claude, "-p", task_text, "--output-format", "text",
            "--append-system-prompt", SYSTEM_PROMPT]
    model = cfg.get("CLAUDE_MODEL")
    if model:
        argv += ["--model", model]
    env = os.environ.copy()
    if cfg.get("ANTHROPIC_BASE_URL"):
        env["ANTHROPIC_BASE_URL"] = cfg["ANTHROPIC_BASE_URL"]
    if cfg.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = cfg["ANTHROPIC_API_KEY"]
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, cwd=str(work_dir),
        encoding="utf-8", errors="replace", env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"claude завершился с кодом {result.returncode}: "
                           f"{(result.stderr or '').strip()[:500]}")
    return (result.stdout or "").strip()


class Bot:
    def __init__(self, env):
        token = env.get("BOT_TOKEN")
        if not token:
            sys.exit("BOT_TOKEN не заполнен в .env")
        self.tg = Telegram(token)
        ids = env.get("ALLOWED_CHAT_IDS", "")
        self.allowed = {int(x) for x in ids.split(",") if x.strip()}
        self.claude_cfg = {
            "ANTHROPIC_BASE_URL": env.get("ANTHROPIC_BASE_URL", ""),
            "ANTHROPIC_API_KEY": env.get("ANTHROPIC_API_KEY", ""),
            "CLAUDE_MODEL": env.get("CLAUDE_MODEL", ""),
        }
        self.work_dir = BASE_DIR / env.get("WORK_DIR", "work")
        self.asr = WhisperASR(env.get("WHISPER_MODEL", "small"))
        self.ledger = DedupeLedger(BASE_DIR / "ledger.jsonl")
        self.offset = int(os.environ.get("VIKA_LITE_OFFSET", "0"))
        self.tmp = BASE_DIR / ".tmp"
        self.tmp.mkdir(exist_ok=True)
        # отладочный режим: сохранять голосовое, если распознавание не удалось
        self.keep_failed_voice = env.get("DEBUG_KEEP_VOICE", "0") == "1"

    def run(self):
        print("[bot] запущен, жду сообщения...")
        while True:
            try:
                for update in self.tg.call(
                    "getUpdates", offset=self.offset, timeout=30
                ):
                    self.offset = update["update_id"] + 1
                    self.handle(update)
            except requests.exceptions.RequestException as e:
                print("[bot] сеть:", e)
                time.sleep(5)

    def handle(self, update):
        uid = update["update_id"]
        if self.ledger.seen(uid):
            return
        msg = update.get("message") or {}
        chat_id = msg.get("chat", {}).get("id")
        if chat_id is None:
            self.ledger.mark(uid, "skipped")
            return
        if self.allowed and chat_id not in self.allowed:
            self.tg.send(chat_id, "Этот бот работает только с разрешёнными чатами.")
            self.ledger.mark(uid, "forbidden")
            return

        if msg.get("voice"):
            self.ledger.mark(uid, "processing")
            self.tg.send(chat_id, "👍", reply_to=msg["message_id"])
            try:
                task = self.voice_to_text(msg["voice"])
            except Exception as e:
                self.ledger.mark(uid, "error")
                print(f"[bot] ошибка распознавания голосового: {e}")
                self.tg.send(chat_id,
                             "Не смогла разобрать голосовое — попробуйте ещё раз "
                             "или отправьте текстом.", reply_to=msg["message_id"])
                return
        else:
            text = (msg.get("text") or msg.get("caption") or "").strip()
            if text == "/id":
                self.ledger.mark(uid, "done")
                self.tg.send(chat_id, f"Ваш chat_id: {chat_id}")
                return
            if not text or text.startswith("/"):
                self.ledger.mark(uid, "skipped")
                return
            self.ledger.mark(uid, "processing")
            self.tg.send(chat_id, "✅ Приняла, приступаю", reply_to=msg["message_id"])
            task = text

        if not task:
            self.tg.send(chat_id, "Не смогла разобрать сообщение — попробуйте ещё раз.",
                         reply_to=msg["message_id"])
            return

        try:
            answer = run_claude(task, self.work_dir, self.claude_cfg)
            self.ledger.mark(uid, "done")
            self.tg.send(chat_id, answer or "Задача выполнена, но ответ пуст.",
                         reply_to=msg["message_id"])
        except Exception as e:
            self.ledger.mark(uid, "error")
            self.tg.send(chat_id, f"Ошибка при выполнении: {e}",
                         reply_to=msg["message_id"])

    def voice_to_text(self, voice):
        dest = self.tmp / f"{voice['file_unique_id']}.ogg"
        try:
            self.tg.download(voice["file_id"], dest)
            return self.asr.transcribe(dest)
        except Exception:
            # файл оставляем в .tmp для диагностики причины сбоя
            import traceback
            traceback.print_exc()
            raise
        finally:
            if not self.keep_failed_voice:
                dest.unlink(missing_ok=True)


if __name__ == "__main__":
    env = load_env()
    Bot(env).run()
