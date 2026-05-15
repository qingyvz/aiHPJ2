import google.generativeai as genai
import os
import json
import time


class GeminiOptimizer:
    def __init__(self, api_key):
        # 1. 配置 API Key
        genai.configure(api_key=api_key)

        # 2. 定义模型：Flash 负责执行和测试，Pro 负责高智商优化和评审
        self.model_flash = genai.GenerativeModel('gemini-1.5-flash')
        self.model_pro = genai.GenerativeModel('gemini-1.5-pro')

        # 3. 加载 Prompts (从你指定的 systemPrompt 文件夹)
        self.prompt_templates = self._load_all_prompts()

    def _load_all_prompts(self):
        """读取 systemPrompt 文件夹内的所有 .md 文件"""
        prompts = {}
        paths = {
            "optimizer": "systemPrompt/optimizer.md",
            "executor": "systemPrompt/executor.md",
            "critic": "systemPrompt/critic.md"
        }
        for key, path in paths.items():
            if not os.path.exists(path):
                # 兼容性处理：如果目录不存在则创建
                os.makedirs(os.path.dirname(path), exist_ok=True)
                # 如果文件不存在，这里会抛出异常提醒你创建
                if not os.path.exists(path):
                    raise FileNotFoundError(f"请在目录下创建文件: {path}")

            with open(path, "r", encoding="utf-8") as f:
                prompts[key] = f.read()
        return prompts

    def call_gemini(self, system_prompt, user_prompt, use_pro=False, is_json=False):
        """适配 Gemini 的统一调用接口"""
        model = self.model_pro if use_pro else self.model_flash

        # 配置生成参数
        config = {
            "temperature": 0.7,
            "max_output_tokens": 1024,
        }

        # 如果需要 JSON 格式，Gemini 的写法如下
        if is_json:
            config["response_mime_type"] = "application/json"

        # 拼接指令（Gemini 官方推荐将系统指令和用户输入明确区分）
        combined_prompt = f"SYSTEM INSTRUCTION:\n{system_prompt}\n\nUSER INPUT:\n{user_prompt}"

        try:
            response = model.generate_content(
                combined_prompt,
                generation_config=genai.types.GenerationConfig(**config)
            )
            return response.text
        except Exception as e:
            return f"Error: {str(e)}"

    def optimize_loop(self, original_task, max_rounds=3):
        print(f"🌟 原始任务: {original_task}")
        current_best_prompt = original_task
        feedback = "这是第一次迭代，请将其重构为专业的结构化 Prompt。"

        for i in range(max_rounds):
            print(f"\n--- [ 正在进行第 {i + 1} 轮优化 ] ---")

            # 1. 优化器工作 (使用 Pro 模型，因为它最聪明)
            opt_input = f"原始任务: {original_task}\n当前 Prompt: {current_best_prompt}\n改进建议: {feedback}"
            refined_prompt = self.call_gemini(
                self.prompt_templates["optimizer"],
                opt_input,
                use_pro=True
            )
            print(">> 优化器：新 Prompt 已生成 (Gemini 1.5 Pro)")

            # 2. 执行者工作 (使用 Flash 模型，速度最快)
            test_output = self.call_gemini(
                self.prompt_templates["executor"],
                refined_prompt,
                use_pro=False
            )
            print(">> 执行者：任务模拟运行完成 (Gemini 1.5 Flash)")

            # 3. 裁判评价 (使用 Pro 模型确保评分精准，开启 JSON 模式)
            critic_input = f"任务: {original_task}\n测试的 Prompt: {refined_prompt}\n生成的结果: {test_output}"
            evaluation_json = self.call_gemini(
                self.prompt_templates["critic"],
                critic_input,
                use_pro=True,
                is_json=True
            )

            # 解析评分
            try:
                # Gemini 的 JSON 响应通常非常标准，无需复杂清洗
                eval_data = json.loads(evaluation_json)
                score = eval_data.get("score", 0)
                feedback = eval_data.get("suggestion", "继续精简指令。")

                print(f">> 裁判打分: {score}/100")
                print(f">> 改进建议: {feedback}")

                if score >= 90:
                    print("\n✅ 达到预定质量标准！")
                    return refined_prompt
            except Exception as e:
                print(f">> 裁判输出解析失败: {e}，尝试进入下一轮迭代")

            current_best_prompt = refined_prompt
            # Gemini 免费版有请求频率限制 (RPM)，建议留出缓冲
            time.sleep(2)

        print("\n⚠️ 已达到最大迭代次数。")
        return current_best_prompt


# --- 主程序入口 ---
if __name__ == "__main__":
    # 请填入你在 Google AI Studio 获取的 API KEY
    GOOGLE_API_KEY = "你的_GEMINI_API_KEY"

    optimizer = GeminiOptimizer(GOOGLE_API_KEY)

    task = "写一个程序员在深夜加班遇到猫的治愈小故事"
    final_prompt = optimizer.optimize_loop(task)

    print("\n" + "=" * 50)
    print("【最终优化完成的 Prompt】")
    print(final_prompt)