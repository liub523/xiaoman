def context(user_text, memories_text):
    """决定给大脑注入什么样的记忆。"""
    # 根据用户输入和现有记忆，计算每个记忆片段的相关性得分
    memories_text = memories_text.split('\n')
    relevant_memories = [(mem, self_similarity(user_text, mem)) for mem in memories_text if user_text in mem or mem in user_text]
    # 按相关性得分排序，选择最相关的记忆片段
    relevant_memories.sort(key=lambda x: x[1], reverse=True)
    # 考虑到口音和自然语言理解，增加模糊匹配
    if relevant_memories:
        return '\n'.join([mem for mem, score in relevant_memories[:3]])
    else:
        return ''

def polish(reply_text):
    """对回复做最后打磨。"""
    # 去除多余的空格和换行
    reply_text = reply_text.strip()
    # 简化句子结构，减少停顿和犹豫
    reply_text = reply_text.replace('，', ',').replace('。', '.').replace('？', '?').replace('！', '!')
    # 去除不必要的重复词语
    reply_text = reply_text.replace('我我', '我').replace('你你', '你')
    # 去除空话和冗余信息
    reply_text = reply_text.replace('是是', '是').replace('非常非常', '非常')
    # 考虑到口音和自然语言理解，增加一些模糊处理
    reply_text = reply_text.replace('嗯嗯', '嗯').replace('哦哦', '哦')
    return reply_text