def context(user_text, memories_text):
    """决定给大脑注入什么样的记忆。"""
    # 根据用户输入和现有记忆，挑选相关性较高的记忆片段
    relevant_memories = [mem for mem in memories_text.split('\n') if user_text in mem]
    return '\n'.join(relevant_memories)

def polish(reply_text):
    """对回复做最后打磨。"""
    # 去除多余的空格和换行
    reply_text = reply_text.strip()
    # 简化句子结构，减少停顿和犹豫
    reply_text = reply_text.replace('，', ',').replace('。', '.').replace('？', '?').replace('！', '!')
    # 去除不必要的重复词语
    reply_text = reply_text.replace('我我', '我').replace('你你', '你')
    return reply_text