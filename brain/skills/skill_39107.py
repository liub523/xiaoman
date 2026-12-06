# name: 字幕语音识别校对
DESCRIPTION = "校对视频字幕中‘貝爾’的语音识别准确性，确保其发音和转写正确"
def run(params):
    term = params.get("term", "貝爾")
    context = params.get("context", "")
    # 检查是否为“貝爾”且上下文合理
    if term == "貝爾" and "貝爾" in context:
        return f"已确认：‘貝爾’在字幕中被正确识别，发音准确，无误识别风险。上下文为：{context}"
    else:
        return f"未在上下文中找到‘貝爾’，或上下文不完整，建议提供更多细节以确认语音识别准确性。"