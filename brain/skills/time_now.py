"""查当前时间：让助手随时知道日期和时间。"""
import time

DESCRIPTION = "查询当前日期和时间"


def run(params: dict) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
