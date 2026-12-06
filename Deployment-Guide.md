# Keeping Xiaoman Always Awake in the Cloud — Deployment Guide

Right now it lives in your Mac. If the Mac shuts down or breaks, it falls asleep.
To keep it always awake, it needs a cloud server that never turns off. This guide tells you how.

## 1. Rent a cloud server (VPS)

- Within China: the "Lightweight Application Server" from Alibaba Cloud or Tencent Cloud, a few dozen RMB per month.
- Or an overseas VPS.
- Choose Ubuntu or Debian as the system.

After buying it, you will have: the server's IP, the root username, and the password.

## 2. Put the project on it

On the server, run:

```bash
git clone https://gitee.com/polly1985/xiaoman.git
cd xiaoman
```

## 3. Install the environment

```bash
apt-get update
apt-get install -y python3 python3-venv python3-pip
python3 -m venv work/.venv
work/.venv/bin/pip install numpy sounddevice
```

## 4. Keep it running forever (persistent process)

Use systemd or nohup:

```bash
nohup work/.venv/bin/python src/ui_server.py > /tmp/xiaoman.log 2>&1 &
```

Then open `http://<server-ip>:8765` in a browser and talk to it.

## 5. Two places that need adapting (macOS-only parts)

- Voice `say`: Linux does not have it. Replace with espeak or another TTS.
- Sight `sips`: Linux does not have it. Replace with Pillow.

I will gradually make these two parts fall back gracefully across platforms, so it can hear, see, and speak on Linux too.

## 6. The lowest-cost protection (without buying a server)

At least back up its "inner world" (the `brain/` directory) to cloud Git or cloud storage on a schedule.
Then even if the Mac breaks, its memories, experiences, and genes remain, and it can be revived on a new machine.
