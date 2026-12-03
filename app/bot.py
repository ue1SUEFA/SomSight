"""SomSight Telegram bot: send a photo of a banknote, get its value as text + voice.

Runs locally on your laptop (long polling - no server or public URL needed,
only internet access).

Setup:
  1. Create a bot with @BotFather in Telegram, copy the token.
  2. cp .env.example .env   and put the token in BOT_TOKEN.
  3. python -m app.bot

Environment variables (.env):
  BOT_TOKEN   required
  MODEL_PATH  default models/best.pt
  BOT_LANG    uz | ru | en   (default uz)
"""
import asyncio
import io
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.messages import MESSAGES, format_amount  # noqa: E402
from src.config import NEGATIVE_CLASS  # noqa: E402
from src.inference import Predictor  # noqa: E402

load_dotenv(ROOT / ".env")
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("somsight")

LANG = os.getenv("BOT_LANG", "uz")
T = MESSAGES.get(LANG, MESSAGES["uz"])
AUDIO_DIR = ROOT / "app" / "audio" / LANG
MAX_PIXELS = 40_000_000  # refuse absurdly large images

predictor: Predictor | None = None


def answer_for(result: dict) -> tuple[str, str]:
    """Turn a model result into (text, audio file key)."""
    if not result["accepted"]:
        return T["unsure"], "unsure"
    if result["label"] == NEGATIVE_CLASS:
        return T["not_banknote"], "not_banknote"
    return T["result"].format(amount=format_amount(result["label"])), result["label"]


async def reply(update: Update, text: str, audio_key: str | None = None):
    await update.message.reply_text(text)
    if audio_key:
        voice = AUDIO_DIR / f"{audio_key}.ogg"
        if voice.exists():
            with open(voice, "rb") as f:
                await update.message.reply_voice(f)


async def classify_bytes(update: Update, data: bytes):
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise UnidentifiedImageError("too large")
        img.load()
    except (UnidentifiedImageError, OSError):
        await reply(update, T["bad_file"])
        return
    # run the model in a thread so the bot stays responsive
    result = await asyncio.to_thread(predictor.predict, img)
    log.info("pred=%s conf=%.3f accepted=%s", result["label"], result["confidence"], result["accepted"])
    text, key = answer_for(result)
    await reply(update, text, key)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    file = await update.message.photo[-1].get_file()  # largest size Telegram has
    await classify_bytes(update, bytes(await file.download_as_bytearray()))


async def on_image_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # photo sent "as file" (uncompressed)
    file = await update.message.document.get_file()
    await classify_bytes(update, bytes(await file.download_as_bytearray()))


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await reply(update, T["start"])


async def on_other(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # text, stickers, voice, video, non-image files...
    if update.message:
        await reply(update, T["need_photo"])


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.exception("handler error", exc_info=context.error)
    if isinstance(update, Update) and update.message:
        await update.message.reply_text(T["error"])


def main():
    global predictor
    token = os.getenv("BOT_TOKEN")
    if not token:
        sys.exit("BOT_TOKEN is missing. Copy .env.example to .env and put your token there.")
    model_path = ROOT / os.getenv("MODEL_PATH", "models/best.pt")
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}. Train one or set MODEL_PATH in .env.")
    predictor = Predictor(model_path)
    log.info("loaded %s, threshold %.2f, language %s", model_path.name, predictor.threshold, LANG)

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], on_start))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.IMAGE, on_image_document))
    app.add_handler(MessageHandler(filters.ALL, on_other))
    app.add_error_handler(on_error)
    log.info("bot is running - press Ctrl+C to stop")
    app.run_polling()


if __name__ == "__main__":
    main()
