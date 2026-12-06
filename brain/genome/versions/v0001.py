# 这是小满的基因。你可以改进，但请保留这两个函数签名。
GENERATION = 1


def context(user_text, memories_text):
    """决定给大脑注入什么样的记忆。"""
    return memories_text


def polish(reply_text):
    """对回复做最后打磨。"""
    return reply_text
