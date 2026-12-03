"""All texts the bot says. Edit freely. Choose the language with BOT_LANG=uz|ru|en.

Please have a native speaker check the Uzbek texts.
"""
MESSAGES = {
    "uz": {
        "start": "Assalomu alaykum! Banknotning suratini yuboring - men uning qiymatini aytaman.",
        "result": "Bu {amount} so'm.",
        "unsure": "Ishonchim komil emas. Iltimos, banknotni yaxshiroq yorug'likda qaytadan suratga oling.",
        "not_banknote": "Bu banknotga o'xshamaydi. Iltimos, bitta banknot suratini yuboring.",
        "need_photo": "Iltimos, banknotning suratini yuboring.",
        "bad_file": "Rasmni ocha olmadim. Iltimos, boshqa surat yuboring.",
        "error": "Xatolik yuz berdi. Iltimos, yana urinib ko'ring.",
    },
    "ru": {
        "start": "Здравствуйте! Отправьте фото купюры - я скажу её номинал.",
        "result": "Это {amount} сум.",
        "unsure": "Я не уверен. Пожалуйста, переснимите купюру при лучшем освещении.",
        "not_banknote": "Это не похоже на купюру. Пожалуйста, отправьте фото одной купюры.",
        "need_photo": "Пожалуйста, отправьте фото купюры.",
        "bad_file": "Не удалось открыть изображение. Отправьте другое фото.",
        "error": "Произошла ошибка. Попробуйте ещё раз.",
    },
    "en": {
        "start": "Hello! Send me a photo of a banknote and I will tell you its value.",
        "result": "This is {amount} so'm.",
        "unsure": "I'm not sure. Please retake the photo in better light.",
        "not_banknote": "This does not look like a banknote. Please send a photo of one banknote.",
        "need_photo": "Please send a photo of a banknote.",
        "bad_file": "I could not open this image. Please send another photo.",
        "error": "Something went wrong. Please try again.",
    },
}


def format_amount(label: str) -> str:
    return f"{int(label):,}".replace(",", " ")
