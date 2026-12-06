def context(user_text, memories_text):
    """决定给大脑注入什么样的记忆。"""
    # 根据用户输入和现有记忆，计算每个记忆片段的相关性得分
    memories_text = memories_text.split('\n')
    relevant_memories = [(mem, self_similarity(user_text, mem)) for mem in memories_text if user_text in mem]
    # 按相关性得分排序，选择最相关的记忆片段
    relevant_memories.sort(key=lambda x: x[1], reverse=True)
    return '\n'.join([mem for mem, score in relevant_memories])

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
    return reply_text

def self_similarity(text1, text2):
    """计算两个文本的相关性得分。"""
    # 计算两个文本的最长公共子串长度
    def longest_common_substring(s1, s2):
        m = [[0] * (1 + len(s2)) for i in range(1 + len(s1))]
        longest, x_longest = 0, 0
        for x in range(1, 1 + len(s1)):
            for y in range(1, 1 + len(s2)):
                if s1[x - 1] == s2[y - 1]:
                    m[x][y] = m[x - 1][y - 1] + 1
                    if m[x][y] > longest:
                        longest = m[x][y]
                        x_longest = x
                else:
                    m[x][y] = 0
        return longest

    return longest_common_substring(text1, text2)