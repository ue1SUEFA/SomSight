# Voice replies

Record them yourselves, one short file per answer, as OGG/Opus (the format
Telegram uses for voice messages). Put them in a folder per language:

```
app/audio/uz/1000.ogg  2000.ogg ... 200000.ogg  not_banknote.ogg  unsure.ogg
app/audio/ru/...
```

The quickest way is to send yourself voice messages in Telegram and download
them. Or convert any recording:

```bash
ffmpeg -i 50000.m4a -c:a libopus -b:a 32k app/audio/uz/50000.ogg
```

If a file is missing, the bot simply replies with text only.
