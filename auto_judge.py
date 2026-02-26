import os
import re
import json
import csv
from openai import OpenAI

# ================= 配置区 =================
DEEPSEEK_API_KEY = "sk-efd2a55ecece4fdf95e8e976bf4bf165"
JUDGE_MODEL = "deepseek-chat"

RECORD_DIR = "./recording"
PERSONA_DIR = "./data"  # 请确保路径正确，指向你们存放人设的文件夹
OUTPUT_CSV = "interview_eval_results.csv" 

EXTRAVERSION_IDX = 2
NEUROTICISM_IDX = 4

JUDGE_SYSTEM_PROMPT = """
你是一个独立的、极其严谨的临床心理学评估裁判。
你的任务是：阅读一段临床心理访谈记录，并仅基于该受试者在对话中展现的行为模式、语言习惯和情绪反应，推断其大五人格中的【神经质 (Neuroticism)】和【外向性 (Extraversion)】。

打分规则：采用 1.0 到 5.0 的连续刻度。
- 神经质 (1.0 极度情绪稳定, 5.0 极度焦虑/敏感/内耗)
- 外向性 (1.0 极度内向/孤僻, 5.0 极度外向/渴望社交)

【绝对强制】：你的输出必须且只能是一个合法的 JSON 格式，不要输出任何额外的解释。格式如下：
{"neuroticism": 4.5, "extraversion": 2.1}
"""

def get_ground_truth(idx):
    """提取真实的 BigFive 数值并转换为 1-5 分制"""
    # 尝试读取 jsonl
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
            
    # 尝试读取 txt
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

def main():
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
    print(">>> ⚖️ 启动：多智能体访谈质量盲测评估 (全自动目录扫描版) <<<\n")
    
    # 自动扫描 recording 目录下的所有访谈记录
    target_indices = []
    if os.path.exists(RECORD_DIR):
        for filename in os.listdir(RECORD_DIR):
            if filename.endswith("_clinical_interview.txt"):
                idx_str = filename.split('_')[0]
                if idx_str.isdigit():
                    target_indices.append(int(idx_str))
                    
    target_indices = sorted(list(set(target_indices)))
    print(f"🔍 自动检测到 {len(target_indices)} 份访谈记录，准备进行裁判打分...\n")
    
    if not target_indices:
        print("⚠️ 未找到任何访谈记录，请先运行 talk.py 生成数据。")
        return

    results = []
    for idx in target_indices:
        real_n, real_e = get_ground_truth(idx)
        if real_n is None:
            print(f"⚠️ 找不到受试者 {idx} 的真实人设数据，跳过。\n")
            continue
            
        txt_path = os.path.join(RECORD_DIR, f"{idx}_clinical_interview.txt")
        with open(txt_path, "r", encoding="utf-8") as f:
            transcript = f.read()
            
        print(f"正在让裁判盲猜受试者 {idx} 的访谈文本...")
        
        try:
            response = client.chat.completions.create(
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
            
            diff_n = round(abs(real_n - pred_n), 2)
            diff_e = round(abs(real_e - pred_e), 2)
            
            results.append({
                "agent_id": idx,
                "real_n": real_n, "pred_n": pred_n, "diff_n": diff_n,
                "real_e": real_e, "pred_e": pred_e, "diff_e": diff_e
            })
            print(f"✅ 完成！真实 N:{real_n} -> 盲猜 N:{pred_n} | 真实 E:{real_e} -> 盲猜 E:{pred_e}\n")
        except Exception as e:
            print(f"❌ 受试者 {idx} 裁判评估失败: {e}\n")
            
    # 打印表格 & 保存到 CSV
    if len(results) > 0:
        keys = results[0].keys()
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(results)
        
        print("\n" + "="*65)
        print("📊 访谈诱发效度测评结果 (Reverse Assessment Table)")
        print("="*65)
        print(f"{'编号':<4} | {'N(真实)':<8} | {'N(盲猜)':<8} | {'N误差':<6} || {'E(真实)':<8} | {'E(盲猜)':<8} | {'E误差':<6}")
        print("-" * 65)
        
        sum_diff_n = sum_diff_e = 0
        for r in results:
            sum_diff_n += r['diff_n']
            sum_diff_e += r['diff_e']
            print(f"#{r['agent_id']:<3} | {r['real_n']:<8} | {r['pred_n']:<8} | {r['diff_n']:<6} || {r['real_e']:<8} | {r['pred_e']:<8} | {r['diff_e']:<6}")
            
        avg_n = round(sum_diff_n / len(results), 2)
        avg_e = round(sum_diff_e / len(results), 2)
        print("-" * 65)
        print(f"平均绝对误差 (MAE)   | N: {avg_n}  || E: {avg_e}")
        print("="*65)
        print(f"💾 30个样本的数据已成功保存至：{OUTPUT_CSV}")

if __name__ == "__main__":
    main()