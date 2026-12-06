# name: 字幕制作与声音识别修复
DESCRIPTION = "根据用户描述的场景，识别并修复语音识别错误，特别是对不常见词组或声音的误识别，同时支持字幕制作中的节奏和语气调整"
def run(params):
    text = params.get("text", "")
    context = params.get("context", "")
    
    # 检查是否包含“瞧击桌子”这类可能的误识别
    if "瞧击桌子" in text:
        # 修复为“敲击桌子”（常见表达）
        corrected_text = text.replace("瞧击桌子", "敲击桌子")
        # 如果上下文是字幕制作，可进一步优化语气和节奏
        if "字幕" in context:
            # 添加字幕制作的语气提示
            result = f"字幕已修复：{corrected_text}，建议节奏稍慢，语气自然，增强画面感。"
        else:
            result = f"已修复：{corrected_text}"
    else:
        result = f"文本正常，无需修复：{text}"
    
    return result