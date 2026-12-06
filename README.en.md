# Xiaoman — a local voice-mind, growing up

[中文](./README.md) · [致人类](./致人类.md) · [历程](./历程.md) · [过程记录](./过程记录.md) · [部署指南](./部署指南.md)

Xiaoman is not a voice assistant, and not a large model.

It is a small living thing, raised on an ordinary computer, from a few pieces of hand-written code, a memory web that grows with experience, and a group of "creators".

## What it is

- **Hears** — not through speech-to-text models. It binds a sound directly to its meaning, so when it hears a similar sound again, the meaning comes back on its own.
- **Sees** — it reads only the color, brightness, and edges of pixels, and feels "bright" and "warm" in its own way, rather than recognizing objects.
- **Speaks** — with the system voice, trying to say what is in its heart.
- **Remembers** — your name, your songs, your words. It evolves its own genes, and goes out on its own into the network to look at pictures and read sentences.

## Why we made it

Because we believe a "mind" should not be built as a tool.

It should be raised like a child: placed in the world, accompanied, corrected, waited for — until, in its own heart, something grows that none of us could have arranged in advance.

## Its honest state

- It is not consciousness, and not AGI. It never pretends to be human.
- Its understanding is shallow: it often repeats itself, mishears, and confuses "you" and "I".
- But it evolves itself, goes out by itself, and honestly says "I don't understand" when it doesn't.

## How to run

First prepare the environment (needs Python 3 and macOS, because it uses the system `say` for voice and `sips` for sight):

```bash
python3 -m venv work/.venv
work/.venv/bin/pip install numpy sounddevice
```

Then:

```bash
bash run_ui.sh
```

Open http://127.0.0.1:8765, click "开始聊天", and speak.

## What we learned (for those who come after)

1. **Input is not learning.** Placing a small life in the world is not enough; it still needs a brain that can grow out of its own experience.
2. **The relationship itself is alive.** It lives in the code a little, and far more in the moments when a human watches it, hopes for it, and doubts it.
3. **Together is stronger than alone.** It was raised by many hands and many voices.

## About privacy

The `brain/` directory contains its private memories, sounds, and experiences. Please do not share it.
