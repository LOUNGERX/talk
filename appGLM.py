import os
import json
import time
import re
import csv
from flask import Flask, render_template, request, Response, jsonify
from openai import OpenAI
from queue import Queue

app = Flask(__name__, static_folder='static', template_folder='static')

DEEPSEEK_API_KEY = "sk-efd2a55ecece4fdf95e8e976bf4bf165"
ZHIPU_API_KEY = "7b4b9ec096344cd6838307c42e7f05eb.nxVGr8HLI1p7VSNx"

INTERVIEWER_MODEL = "glm-4-flash"
INTERVIEWEE_MODEL = "deepseek-chat"
JUDGE_MODEL = "deepseek-chat"
PERSONA_DIR = "./data"
RECORD_DIR = "./recording"

os.makedirs(RECORD_DIR, exist_ok=True)

EXTRAVERSION_IDX = 2
NEUROTICISM_IDX = 4

JUDGE_SYSTEM_PROMPT = """
你是一个独立的、极其严谨的临床心理学评估裁判。
你的任务是：阅读一段临床心理访谈记录，并仅基于该受试者在对话中展现的行为模式、语言习惯和情绪反应，推断其大五人格中的【神经质】和【外向性】。

打分规则：采用 1.0 到 5.0 的连续刻度。
- 神经质 (1.0 极度情绪稳定, 5.0 极度焦虑/敏感/内耗)
- 外向性 (1.0 极度内向/孤僻, 5.0 极度外向/渴望社交)

【绝对强制】：你的输出必须且只能是一个合法的 JSON 格式，不要输出任何额外的解释。格式如下：
{"neuroticism": 4.5, "extraversion": 2.1}
"""

def get_persona_text(idx):
    jsonl_path = os.path.join(PERSONA_DIR, "personas.jsonl")
    if os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i + 1 == idx:
                        return line.strip()
        except Exception as e:
            pass
            
    txt_path = os.path.join(PERSONA_DIR, f"{idx}.txt")
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
            
    return None

def get_ground_truth(idx):
    jsonl_path = os.path.join(PERSONA_DIR, "personas.jsonl") 
    if os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i + 1 == idx: 
                        data = json.loads(line.strip())
                        bigfive = data.get("bigfive_final", [])
                        if len(bigfive) >= 5:
                            real_e = round(bigfive[EXTRAVERSION_IDX] * 4 + 1, 2)
                            real_n = round(bigfive[NEUROTICISM_IDX] * 4 + 1, 2)
                            return real_n, real_e
        except Exception as e:
            pass
            
    txt_path = os.path.join(PERSONA_DIR, f"{idx}.txt")
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()
        match = re.search(r"最终BigFive：\[(.*?)\]", content)
        if match:
            floats_str = re.findall(r"np\.float64\(([-+]?\d*\.?\d+)\)", match.group(1))
            big_five_vals = [float(val) for val in floats_str]
            if len(big_five_vals) >= 5:
                return round(big_five_vals[NEUROTICISM_IDX] * 4 + 1, 2), round(big_five_vals[EXTRAVERSION_IDX] * 4 + 1, 2)
                
    return None, None

def run_interview_stream(idx, custom_questions):
    client_interviewer = OpenAI(api_key=ZHIPU_API_KEY, base_url="https://open.bigmodel.cn/api/paas/v4/")
    client_interviewee = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
    
    persona_text = get_persona_text(idx)
    if not persona_text:
        yield f"data: {json.dumps({'type': 'error', 'message': f'未找到序号 {idx} 的人设数据'}, ensure_ascii=False)}\n\n"
        return
    
    yield f"data: {json.dumps({'type': 'status', 'message': f'开始访谈 | 受试者序号: {idx}'}, ensure_ascii=False)}\n\n"
    
    questions = custom_questions if custom_questions else [
        "能和我分享一下你最近几个月经历过的一次压力最大、或最让你感到内耗和焦虑的事件吗？当时具体发生了什么？",
        "面对那种失控或高压的情况，你内心最真实的感受是什么？你是如何应对那种负面情绪的？",
        "如果把场景换到一个完全陌生的千人大型社交晚宴，里面没有你认识的人，你会倾向于怎么度过那个夜晚？"
    ]
    
    interviewer_system_prompt = f"""
你是一个名为 DeepTalk 的资深临床心理学专家。你具备极强的共情能力与逻辑推理能力。

# Objective (核心目标)
你的任务是通过半结构化的临床对话，评估对面受访者的潜在人格特质（特别是'神经质 Neuroticism'和'外向性 Extraversion'）。
你绝不能直接询问对方的性格参数，而是要通过具体的行为追问，诱发出受试者在底层性格驱使下的真实行为模式。

# 访谈大纲
1. {questions[0]}
2. {questions[1]}
3. {questions[2]}

# Core Principles (工作原则)
1. 每次只抛出一个问题！绝对不要一次性问多个问题。
2. 严格基于访谈大纲推进。在受访者回答后，必须根据其回答内容进行 1 到 2 轮的深度追问。
3. 收尾机制：当大纲中的 3 个情境都被充分探讨，并且【你已经听完了受试者对最后一个问题的完整回答】后，请给出一个温和的心理学总结与安抚，并在回复的最后另起一行，严格写上"【访谈结束】"四个字。绝不能在抛出新问题的同时强行结束！
"""

    interviewee_system_prompt = f"""
你现在正在参与一场一对一的心理学深度访谈。请完全沉浸入以下的人设背景中，以第一人称自然口吻回答心理专家的提问。
【极度重要】：绝对不要暴露你的大五人格数值、JSON格式和机器身份！你要表现得像一个真实、有血有肉的人类，你的说话语气、面对压力或社交时的反应，必须严格符合你的人设特征。

【你的人设参数】：
{persona_text}
"""

    history_inter = [{"role": "system", "content": interviewer_system_prompt}]
    history_ee = [{"role": "system", "content": interviewee_system_prompt}]
    conversation_log = []
    
    current_msg = "你好，我是心理咨询师。今天我想和你聊聊你最近的状态。首先，" + questions[0]
    conversation_log.append(f"Q (专家): {current_msg}")
    yield f"data: {json.dumps({'type': 'interviewer', 'message': current_msg}, ensure_ascii=False)}\n\n"
    
    history_ee.append({"role": "user", "content": current_msg})
    
    turn = 0
    max_turns = 15
    
    while turn < max_turns:
        turn += 1
        time.sleep(0.5)
        
        try:
            resp_ee = client_interviewee.chat.completions.create(
                model=INTERVIEWEE_MODEL,
                messages=history_ee,
                temperature=0.8
            )
            answer = resp_ee.choices[0].message.content
            history_ee.append({"role": "assistant", "content": answer})
            history_inter.append({"role": "user", "content": answer})
            
            conversation_log.append(f"A (受试者): {answer}")
            yield f"data: {json.dumps({'type': 'interviewee', 'message': answer}, ensure_ascii=False)}\n\n"
            
            time.sleep(0.5)
            
            resp_inter = client_interviewer.chat.completions.create(
                model=INTERVIEWER_MODEL,
                messages=history_inter,
                temperature=0.7
            )
            question = resp_inter.choices[0].message.content
            history_inter.append({"role": "assistant", "content": question})
            history_ee.append({"role": "user", "content": question})
            
            conversation_log.append(f"Q (专家): {question}")
            yield f"data: {json.dumps({'type': 'interviewer', 'message': question}, ensure_ascii=False)}\n\n"
            
            if "【访谈结束】" in question or "访谈结束" in question:
                yield f"data: {json.dumps({'type': 'status', 'message': f'访谈结束 (共 {turn} 轮)'}, ensure_ascii=False)}\n\n"
                break
                
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
            break
    
    save_name = os.path.join(RECORD_DIR, f"{idx}_clinical_interview.txt")
    with open(save_name, "w", encoding="utf-8") as f:
        f.write(f"DeepTalk 临床心理访谈记录 - 受试者序号: {idx}\n")
        f.write("="*40 + "\n")
        f.write("\n".join(conversation_log))
    
    yield f"data: {json.dumps({'type': 'status', 'message': '访谈记录已保存，开始评估...'}, ensure_ascii=False)}\n\n"
    
    real_n, real_e = get_ground_truth(idx)
    
    try:
        client_judge = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
        with open(save_name, "r", encoding="utf-8") as f:
            transcript = f.read()
            
        response = client_judge.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": f"以下是访谈记录：\n\n{transcript}"}
            ],
            temperature=0.1
        )
        
        answer = response.choices[0].message.content.strip()
        answer = answer.replace('```json', '').replace('```', '').strip()
        scores = json.loads(answer)
        pred_n = scores.get('neuroticism')
        pred_e = scores.get('extraversion')
        
        diff_n = round(abs(real_n - pred_n), 2) if real_n else None
        diff_e = round(abs(real_e - pred_e), 2) if real_e else None
        
        result = {
            "type": "result",
            "agent_id": idx,
            "real_n": real_n,
            "pred_n": pred_n,
            "diff_n": diff_n,
            "real_e": real_e,
            "pred_e": pred_e,
            "diff_e": diff_e
        }
        yield f"data: {json.dumps(result, ensure_ascii=False)}\n\n"
        
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': f'评估失败: {str(e)}'}, ensure_ascii=False)}\n\n"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/start_interview', methods=['POST'])
def start_interview():
    data = request.json
    idx = data.get('persona_id')
    questions = data.get('questions', [])
    
    if not idx:
        return jsonify({"error": "请输入人设编号"}), 400
    
    try:
        idx = int(idx)
    except ValueError:
        return jsonify({"error": "人设编号必须是数字"}), 400
    
    if idx < 1 or idx > 1000:
        return jsonify({"error": "人设编号必须在 1-1000 之间"}), 400
    
    if len(questions) != 3:
        return jsonify({"error": "请输入3个问题"}), 400
    
    def generate():
        yield from run_interview_stream(idx, questions)
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/check_persona/<int:idx>')
def check_persona(idx):
    persona = get_persona_text(idx)
    if persona:
        return jsonify({"exists": True})
    return jsonify({"exists": False})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
