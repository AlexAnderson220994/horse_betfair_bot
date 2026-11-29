"""Minimal Telegram Bot API client (long polling). Only talks to TELEGRAM_CHAT_ID."""
from __future__ import annotations

import os

import requests

from . import api  # noqa: F401  (loads .env)


class TelegramError(Exception):
    pass


class Telegram:
    def __init__(self, token_env: str = "TELEGRAM_BOT_TOKEN"):
        self.token = os.environ[token_env]
        self.chat = str(os.environ["TELEGRAM_CHAT_ID"])
        self.offset = None
        self.s = requests.Session()

    def call(self, method: str, http_timeout: float = 30, **params):
        try:
            r = self.s.post(f"https://api.telegram.org/bot{self.token}/{method}", json=params, timeout=http_timeout)
            data = r.json()
        except (requests.RequestException, ValueError) as e:  # network blips / Telegram outages
            raise TelegramError(f"{method}: {type(e).__name__}") from None
        if not data.get("ok"):
            raise TelegramError(f"{method}: {data.get('description')}")
        return data["result"]

    def send(self, text: str, keyboard: list[list[str]] | None = None, inline: list[list[tuple[str, str]]] | None = None):
        """HTML message. keyboard = persistent menu buttons; inline = [(label, callback_data)] rows."""
        chunks, cur = [], ""
        for line in text.split("\n"):  # Telegram's limit is 4096 chars
            if len(cur) + len(line) > 3800:
                chunks.append(cur)
                cur = ""
            cur += line + "\n"
        chunks.append(cur)
        for i, chunk in enumerate(chunks):
            params = dict(chat_id=self.chat, text=chunk.strip() or "-", parse_mode="HTML",
                          disable_web_page_preview=True)
            if i == len(chunks) - 1:
                if inline:
                    params["reply_markup"] = {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row]
                                                                  for row in inline]}
                elif keyboard:
                    params["reply_markup"] = {"keyboard": [[{"text": t} for t in row] for row in keyboard],
                                              "resize_keyboard": True, "is_persistent": True}
            self.call("sendMessage", **params)

    def updates(self, timeout: int = 1) -> list[dict]:
        """New messages / button presses from our chat only: [{"text": ...} | {"data": ..., "callback_id": ...}]."""
        params = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
        if self.offset is not None:
            params["offset"] = self.offset
        out = []
        for u in self.call("getUpdates", http_timeout=timeout + 15, **params):
            self.offset = u["update_id"] + 1
            if "message" in u and str(u["message"]["chat"]["id"]) == self.chat:
                out.append({"text": u["message"].get("text", "")})
            elif "callback_query" in u and str(u["callback_query"]["from"]["id"]) == self.chat:
                out.append({"data": u["callback_query"].get("data", ""), "callback_id": u["callback_query"]["id"]})
        return out

    def answer(self, callback_id: str, text: str = ""):
        try:
            self.call("answerCallbackQuery", callback_query_id=callback_id, text=text)
        except (TelegramError, requests.RequestException):
            pass
