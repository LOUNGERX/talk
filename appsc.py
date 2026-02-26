import os
import re
import json
import time
from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS
from openai import OpenAI

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

DEEPSEEK_API_KEY = "sk-efd2a55ecece4fdf95e8e976bf4bf165"
ZHIPU_API_KEY = "7b4b9ec096344cd6838307c42e7f05eb.nxVGr8HLI1p7VSNx"

INTERVIEWER_MODEL = "glm-4-flash"
INTERVIEWEE_MODEL = "deepseek-chat"
PERSONA_DIR = "./data"
RECORD_DIR = "./recording"

os.makedirs(RECORD_DIR, exist_ok=True)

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
                            real_e = round(bigfive[2] * 4 + 1, 2)
                            real_n = round(bigfive[4] * 4 + 1, 2)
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
                return round(big_five_vals[4] * 4 + 1, 2), round(big_five_vals[2] * 4 + 1, 2)
                
    return None, None

def run_interview(idx, questions):
    client_interviewer = OpenAI(api_key=ZHIPU_API_KEY, base_url="https://open.bigmodel.cn/api/paas/v4/")
    client_interviewee = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
    
    persona_text = get_persona_text(idx)
    if not persona_text:
        yield f"data: {json.dumps({'type': 'error', 'message': f'未找到编号 {idx} 的人设数据'})}\n\n"
        return

    yield f"data: {json.dumps({'type': 'status', 'message': f'开始访谈 - 人设编号: {idx}'})}\n\n"

    INTERVIEWEE_SYSTEM_PROMPT = f"""
你现在正在参与一场一对一的心理学深度访谈。请完全沉浸入以下的人设背景中，以第一人称自然口吻回答心理专家的提问。
【极度重要】：绝对不要暴露你的大五人格数值、JSON格式和机器身份！你要表现得像一个真实、有血有肉的人类，你的说话语气、面对压力或社交时的反应，必须严格符合你的人设特征。

【你的人设参数】：
{persona_text}
"""

    INTERVIEWER_SYSTEM_PROMPT = f"""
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
2. 严格基于访谈大纲推进。在受访者回答后，必须根据其回答内容进行 1 到 2 轮的深度追问（Probing）。
3. 收尾机制：当大纲中的 3 个情境都被充分探讨，请给出一个温和的心理学总结与安抚，并在回复的最后另起一行，严格写上"【访谈结束】"四个字。
"""

    history_inter = [{"role": "system", "content": INTERVIEWER_SYSTEM_PROMPT}]
    history_ee = [{"role": "system", "content": INTERVIEWEE_SYSTEM_PROMPT}]
    conversation_log = []
    
    current_msg = "你好，我是心理咨询师。今天我想和你聊聊你最近的状态。首先，" + questions[0]
    conversation_log.append(f"Q (专家): {current_msg}")
    yield f"data: {json.dumps({'type': 'question', 'speaker': '专家', 'content': current_msg})}\n\n"
    
    history_ee.append({"role": "user", "content": current_msg})
    
    turn = 0
    max_turns = 15
    
    while turn < max_turns:
        turn += 1
        time.sleep(0.5)
        
        resp_ee = client_interviewee.chat.completions.create(
            model=INTERVIEWEE_MODEL,
            messages=history_ee,
            temperature=0.8
        )
        answer = resp_ee.choices[0].message.content
        history_ee.append({"role": "assistant", "content": answer})
        history_inter.append({"role": "user", "content": answer})
        
        conversation_log.append(f"A (受试者): {answer}")
        yield f"data: {json.dumps({'type': 'answer', 'speaker': '受访者', 'content': answer})}\n\n"
        
        resp_inter = client_interviewer.chat.completions.create(
            model=INTERVIEWER_MODEL,
            messages=history_inter,
            temperature=0.7
        )
        question = resp_inter.choices[0].message.content
        history_inter.append({"role": "assistant", "content": question})
        history_ee.append({"role": "user", "content": question})
        
        conversation_log.append(f"Q (专家): {question}")
        yield f"data: {json.dumps({'type': 'question', 'speaker': '专家', 'content': question})}\n\n"
        
        if "【访谈结束】" in question or "访谈结束" in question:
            yield f"data: {json.dumps({'type': 'status', 'message': f'访谈正常结束 (共 {turn} 轮)'})}\n\n"
            break
    
    save_name = os.path.join(RECORD_DIR, f"{idx}_clinical_interview.txt")
    with open(save_name, "w", encoding="utf-8") as f:
        f.write(f"DeepTalk 临床心理访谈记录 - 受试者序号: {idx}\n")
        f.write("="*40 + "\n")
        f.write("\n".join(conversation_log))
    
    yield f"data: {json.dumps({'type': 'save', 'message': f'记录已保存至 {save_name}'})}\n\n"
    
    transcript = "\n".join(conversation_log)
    judge_result = run_judge(idx, transcript)
    if judge_result:
        yield f"data: {json.dumps({'type': 'result', 'data': judge_result})}\n\n"
    
    yield f"data: {json.dumps({'type': 'finished'})}\n\n"

JUDGE_SYSTEM_PROMPT = """
你是一个独立的、极其严谨的临床心理学评估裁判。
你的任务是：阅读一段临床心理访谈记录，并仅基于该受试者在对话中展现的行为模式、语言习惯和情绪反应，推断其大五人格中的【神经质 (Neuroticism)】和【外向性 (Extraversion)】。

打分规则：采用 1.0 到 5.0 的连续刻度。
- 神经质 (1.0 极度情绪稳定, 5.0 极度焦虑/敏感/内耗)
- 外向性 (1.0 极度内向/孤僻, 5.0 极度外向/渴望社交)

【绝对强制】：你的输出必须且只能是一个合法的 JSON 格式，不要输出任何额外的解释。格式如下：
{"neuroticism": 4.5, "extraversion": 2.1}
"""

def run_judge(idx, transcript):
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
    
    real_n, real_e = get_ground_truth(idx)
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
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
        
        result = {
            "agent_id": idx,
            "real_n": real_n,
            "pred_n": pred_n,
            "diff_n": round(abs(real_n - pred_n), 2) if real_n else None,
            "real_e": real_e,
            "pred_e": pred_e,
            "diff_e": round(abs(real_e - pred_e), 2) if real_e else None
        }
        return result
    except Exception as e:
        return {"error": str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/available-personas')
def available_personas():
    max_num = 0
    for filename in os.listdir(PERSONA_DIR):
        if filename.endswith('.txt') and filename.replace('.txt', '').isdigit():
            num = int(filename.replace('.txt', ''))
            if num > max_num:
                max_num = num
    return jsonify({"max_persona": max_num})

@app.route('/api/interview', methods=['POST'])
def interview():
    data = request.json
    idx = data.get('persona_id')
    questions = data.get('questions', [])
    
    if len(questions) != 3:
        return jsonify({"error": "必须提供3个问题"})
    
    return Response(run_interview(int(idx), questions), mimetype='text/event-stream')

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    print("服务器启动中... http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
