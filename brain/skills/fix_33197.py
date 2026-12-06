DESCRIPTION = "模仿指定说话人的语气进行回复"
def run(params):
    # 假设 params 里有 'target_speaker' 关键字，表示要模仿的说话人
    target_speaker = params.get('target_speaker', '')
    return f"好的，我会努力模仿 {target_speaker} 的语气进行回复。"