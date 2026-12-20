# THEaiBrain

THEaiBrain is THEsmartHome's AI brain. It learns how the household lives, suggests what the house could do and recognises who is speaking.

This app is for a house **without a computer for AI**. The brain's own work is light and runs here, on Home Assistant. Writing each suggestion is the heavy part, and that is done by the cloud AI you already use in Home Assistant, such as ChatGPT, through Home Assistant's AI task. The app tells it what has happened in the house and what it may suggest; the cloud does the GPU work.

With a Mac or a Windows PC that can run a language model, install THEaiBrain on that computer instead. See [THEaiBrain](https://github.com/Hemportalen/THEsmartHome/tree/main/THEaiBrain).

## Before you start

1. Install THEsmartHome (the integration, through HACS).
2. Set up a cloud AI in Home Assistant, for example **OpenAI**, **Google Generative AI** or **Anthropic**.
3. Choose it as the AI task: **Settings → System → General → AI suggestions**.

## Install

1. Install **THEaiBrain** and press **Start**. The first start takes a few minutes.
2. Home Assistant says that THEsmartHome found THEaiBrain. Accept it under **Settings → Devices & services**.

   If it does not show up: open the app's **Log** tab. It shows the address and the token. Enter them under **Settings → Devices & services → THEsmartHome → Configure → Assistant**.

That is all. Suggestions start after a few days, when the brain has learnt the house's habits.

## Settings

| Setting | What it does |
|---|---|
| AI task | The AI task entity to use. Empty: the one chosen in Home Assistant. |
| Recognise who is speaking | The voice model runs in the app, on the processor, and is downloaded the first time (about 80 MB). Turn it off on a slow machine such as a Raspberry Pi 4. |
| Ollama | Use Ollama on another computer instead of the cloud AI. Then nothing leaves the house. |

## What the cloud AI gets

The names of the rooms and the devices it may suggest something for, the habits in words ("the kitchen light is usually off by 22:50 on weekdays"), what is out of the ordinary right now and the answers to earlier suggestions. It never gets audio, voice profiles or the history itself.

## Training the wake word

Training *Hej huset* needs a graphics card, so the app has it done in **Google Colab**, for free on Google's graphics cards:

1. Press **Optimera väckningsordet** on a panel. Home Assistant shows a notification with a link and a code.
2. Open the link, sign in with a Google account and paste the code.
3. Choose **Runtime → Run all** and keep the tab open for about an hour. The panels show how far it has come.

The new version comes back to Home Assistant by itself and is used only if it is better than the one in use. Colab reaches Home Assistant through its address on the internet, so this needs **Home Assistant Cloud** or an external URL (**Settings → System → Network**). The recordings of the wake word are sent to Google for the training and are gone when the Colab session ends.

## The house's own voice

Every assistant in the house can speak with one natural Swedish voice. It is made in Google Colab from a recording of someone who has said yes to it, or from Chatterbox's own voice: call **thesmarthome.train_house_voice** in Home Assistant, open the notebook in the notification and paste the code. Chatterbox reads a few thousand Swedish sentences with the voice, Whisper throws away the ones that come out wrong, and a Piper voice is trained on the rest, so it answers as fast as Piper. Everything is kept in your Google Drive (THEsmartHome/husets-rost): if Colab stops, run the notebook again with the same code. A short trial comes back after a few hours, to hear it; the full training takes longer, much less with a faster graphics card (Colab Pro). Home Assistant puts each version in Piper and, when it is done, makes it the voice of every assistant.
