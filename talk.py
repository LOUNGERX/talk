import os
import json
import time
import random
from openai import OpenAI

# ================= 核心配置区 =================

# 1. 访谈控制参数 (科学随机抽样)
random.seed(2026)  # 设定随机种子，确保论文数据可复现
TOTAL_PERSONAS = 2000  # 你们底层人设的总数量 (请根据实际情况修改)
SAMPLE_SIZE = 30       # 黄金样本量，足以支撑计算皮尔逊相关系数
TARGET_INDICES = sorted(random.sample(range(1, TOTAL_PERSONAS + 1), SAMPLE_SIZE))

print(f"🎯 本次随机抽取的访谈对象序号为 ({SAMPLE_SIZE}人): {TARGET_INDICES}")

# 针对心理学特质（神经质与外向性）的诱发性行为事件访谈大纲
INTERVIEW_OUTLINE = [
    "能和我分享一下你最近几个月经历过的一次压力最大、或最让你感到内耗和焦虑的事件吗？当时具体发生了什么？",
    "面对那种失控或高压的情况，你内心最真实的感受是什么？你是如何应对那种负面情绪的？",
    "如果把场景换到一个完全陌生的千人大型社交晚宴，里面没有你认识的人，你会倾向于怎么度过那个夜晚？"
]

# 2. API 配置 (请确保 API Key 正确)
DEEPSEEK_API_KEY = "sk-efd2a55ecece4fdf95e8e976bf4bf165"
ZHIPU_API_KEY = "7b4b9ec096344cd6838307c42e7f05eb.nxVGr8HLI1p7VSNx"

# 3. 模型与路径配置
INTERVIEWER_MODEL = "glm-4-flash" 
INTERVIEWEE_MODEL = "deepseek-chat"
PERSONA_DIR = "./data"  # 请确保路径正确，指向你们存放人设的文件夹
RECORD_DIR = "./recording"      

os.makedirs(RECORD_DIR, exist_ok=True)

# ================= 访谈者提示词 (专家 Agent) =================

INTERVIEWER_SYSTEM_PROMPT = f"""
你是一个名为 DeepTalk 的资深临床心理学专家。你具备极强的共情能力与逻辑推理能力。

# Objective (核心目标)
你的任务是通过半结构化的临床对话，评估对面受访者的潜在人格特质（特别是'神经质 Neuroticism'和'外向性 Extraversion'）。
你绝不能直接询问对方的性格参数，而是要通过具体的行为追问，诱发出受试者在底层性格驱使下的真实行为模式。

# 访谈大纲
1. {INTERVIEW_OUTLINE[0]}
2. {INTERVIEW_OUTLINE[1]}
3. {INTERVIEW_OUTLINE[2]}

# Core Principles (工作原则)
1. 每次只抛出一个问题！绝对不要一次性问多个问题。
2. 严格基于访谈大纲推进。在受访者回答后，必须根据其回答内容进行 1 到 2 轮的深度追问（Probing）（例如：“你当时为什么会那么想？”“能具体描述一下你的生理反应吗？”）。
3. 收尾机制：当大纲中的 3 个情境都被充分探讨，并且【你已经听完了受试者对最后一个问题的完整回答】后，请给出一个温和的心理学总结与安抚，并在回复的最后另起一行，严格写上“【访谈结束】”四个字。绝不能在抛出新问题的同时强行结束！
"""

# ================= 主程序 =================

def get_persona_text(idx):
    """从人设库中读取指定行号/编号的人设"""
    # 如果你们用的是 JSONL 文件:
    jsonl_path = os.path.join(PERSONA_DIR, "personas.jsonl")
    if os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i + 1 == idx:
                        return line.strip()
        except Exception as e:
            print(f"读取人设失败: {e}")
            
    # 如果你们用的是独立的 txt 文件 (如 1.txt, 2.txt):
    txt_path = os.path.join(PERSONA_DIR, f"{idx}.txt")
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
            
    return None

def main():
    client_interviewer = OpenAI(api_key=ZHIPU_API_KEY, base_url="https://open.bigmodel.cn/api/paas/v4/")
    client_interviewee = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

    for idx in TARGET_INDICES:
        print(f"\n========== 开始临床心理访谈 | 序号: {idx} ==========")
        
        persona_text = get_persona_text(idx)
        if not persona_text:
            print(f"⚠️ 未找到序号 {idx} 的人设数据，跳过该访谈。")
            continue
            
        INTERVIEWEE_SYSTEM_PROMPT = f"""
你现在正在参与一场一对一的心理学深度访谈。请完全沉浸入以下的人设背景中，以第一人称自然口吻回答心理专家的提问。
【极度重要】：绝对不要暴露你的大五人格数值、JSON格式和机器身份！你要表现得像一个真实、有血有肉的人类，你的说话语气、面对压力或社交时的反应，必须严格符合你的人设特征。

【你的人设参数】：
{persona_text}
"""

        history_inter = [{"role": "system", "content": INTERVIEWER_SYSTEM_PROMPT}]
        history_ee = [{"role": "system", "content": INTERVIEWEE_SYSTEM_PROMPT}]
        conversation_log = []
        
        current_msg = "你好，我是心理咨询师。今天我想和你聊聊你最近的状态。首先，" + INTERVIEW_OUTLINE[0]
        conversation_log.append(f"Q (专家): {current_msg}")
        print(f"Q (专家): {current_msg}")
        
        history_ee.append({"role": "user", "content": current_msg})
        
        turn = 0
        max_turns = 15 
        
        while turn < max_turns:
            turn += 1
            time.sleep(1) 
            
            # 受试者回答
            resp_ee = client_interviewee.chat.completions.create(
                model=INTERVIEWEE_MODEL,
                messages=history_ee,
                temperature=0.8
            )
            answer = resp_ee.choices[0].message.content
            history_ee.append({"role": "assistant", "content": answer})
            history_inter.append({"role": "user", "content": answer}) 
            
            print(f"A (受试者): {answer}\n")
            conversation_log.append(f"A (受试者): {answer}\n")
            
            # 专家追问
            resp_inter = client_interviewer.chat.completions.create(
                model=INTERVIEWER_MODEL,
                messages=history_inter,
                temperature=0.7
            )
            question = resp_inter.choices[0].message.content
            history_inter.append({"role": "assistant", "content": question})
            history_ee.append({"role": "user", "content": question}) 
            
            print(f"Q (专家): {question}")
            conversation_log.append(f"Q (专家): {question}")
            
            if "【访谈结束】" in question or "访谈结束" in question:
                print(f"--- 访谈正常结束 (共 {turn} 轮) ---")
                break

        save_name = os.path.join(RECORD_DIR, f"{idx}_clinical_interview.txt")
        with open(save_name, "w", encoding="utf-8") as f:
            f.write(f"DeepTalk 临床心理访谈记录 - 受试者序号: {idx}\n")
            f.write("="*40 + "\n")
            f.write("\n".join(conversation_log))
        print(f"✅ 记录已保存至 {save_name}")

if __name__ == "__main__":
    main()