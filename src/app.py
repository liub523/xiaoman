"""终端版主程序：麦克风 → 语音识别 → 本地大模型（含工具）→ 语音合成。"""
import signal
import sys

import agent
import asr
import brain
import config
import llm
import tts


def main() -> None:
    brain.ensure_brain()
    if not llm.server_ready():
        print("本地大模型服务未就绪。请先运行 run.sh 启动 llama-server。")
        sys.exit(1)
    if not config.WHISPER_MODEL.exists():
        print(f"找不到语音识别模型：{config.WHISPER_MODEL}")
        sys.exit(1)

    print("我在听，开始说话吧（Ctrl+C 退出）。")

    def bye(sig=None, frame=None):
        print("\n再见，我去休息啦。")
        sys.exit(0)

    signal.signal(signal.SIGINT, bye)

    while True:
        print("（聆听中……）", end="", flush=True)
        audio = asr.record_utterance()
        text = asr.transcribe(audio) if audio is not None else ""
        if not text:
            print("\r          \r", end="", flush=True)
            continue
        print(f"\r你：{text}")
        if any(k in text for k in ("退出程序", "关闭程序", "关机了", "再见小满")):
            tts.speak("好的，那我先去休息啦，随时叫我。")
            bye()

        result = agent.respond(text)
        reply = result["reply"]
        print(f"小满：{reply}")
        tts.speak(reply)


if __name__ == "__main__":
    main()
