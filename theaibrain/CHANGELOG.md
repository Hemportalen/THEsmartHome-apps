# Changelog

## 0.9.0

- Eight languages: English (default), Swedish, German, French, Norwegian, Danish, Spanish and Finnish. Suggestions and habits are written in the house's language, chosen in THEsmartHome's admin panel. When it changes, the suggestion on show is withdrawn and written again.
- The app's settings are in the same eight languages.
- Talking with the house (/samtal, only on a computer of its own) follows the language too, with Ryan as the English voice.

## 0.8.0

- Talking with the house in full duplex, on THEaiBrain on a computer of its own: http://localhost:8765/samtal. Whisper, Ollama and Piper with the house's voice, and you can talk over it. Not in this app (it has no Ollama of its own); the page says so.

## 0.7.0

- The house's own voice: one natural Swedish voice for every assistant. It is made in Google Colab (train_house_voice.ipynb) from a recording of someone who has said yes to it, or from Chatterbox's own voice: Chatterbox reads Swedish sentences, Whisper checks them and a Piper voice is trained on them, so it is as fast as Piper. The work is kept in Google Drive and goes on if Colab stops. Home Assistant puts the voice in Piper and gives it to every assistant.

## 0.6.2

- The habits are kept when the brain or Home Assistant restarts, new devices reach the brain within seconds instead of within an hour, and the brain looks for suggestions again at once when the house changes.

## 0.6.1

- The brain can also leave the writing of a suggestion to THEsmartHome, which asks the AI task chosen under Configure › Assistant. The brain still decides and checks what may be suggested. Voices and the wake word are unchanged.

## 0.6.0

- The wake word can be trained in Google Colab, for free on Google's graphics cards. Optimera väckningsordet shows a notification in Home Assistant with a link and a code; press Run all in Colab and the new version comes back by itself. It is used only if it is better. Needs Home Assistant Cloud or an external URL.
- The app's log shows the brain's address and token, to enter them by hand if THEsmartHome did not find the brain by itself.

## 0.5.0

- First version of THEaiBrain as an app. The brain keeps the history, finds the habits and decides when to suggest something; the suggestion is written by the cloud AI chosen in Home Assistant (AI task), or by Ollama on another computer. Voice recognition runs in the app. THEsmartHome finds the brain by itself.
