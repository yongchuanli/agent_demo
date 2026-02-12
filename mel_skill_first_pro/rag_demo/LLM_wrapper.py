import requests
import json
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class LLMWrapper:
    """
    专门连接 Gemini-2.5-Pro 大模型的包装类
    """
    # 填入你 curl 命令中的新 Key
    API_TOKEN = '这里写你的密钥'
    
    # 中转站地址
    BASE_URL = 'https://yunai.chat/v1/chat/completions'

    @staticmethod
    def call_gemini(data: list, model_name: str = "gemini-2.5-pro", temperature: float = 0.7) -> tuple:
        """
        :param data: 符合 OpenAI 格式的 messages 列表，例如 [{"role": "user", "content": "你好"}]
        :param model_name: 模型名称
        :param temperature: 温度参数
        :return: (请求详情, 模型回答内容)
        """
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {LLMWrapper.API_TOKEN}'
        }
        
        payload = {
            "model": model_name,
            "messages": data,
            "temperature": temperature,
            "stream": False  # 非流式输出
        }
        
        detail = {'headers': headers, 'payload': payload}
        
        try:
            logging.info(f"正在请求模型: {model_name}...")
            response = requests.post(LLMWrapper.BASE_URL, headers=headers, json=payload, timeout=60)
            
            # 检查 HTTP 状态码
            response.raise_for_status()
            
            response_json = response.json()
            
            # 提取模型回答内容
            if 'choices' in response_json and len(response_json['choices']) > 0:
                content = response_json['choices'][0]['message']['content']
                # 简单清洗：去掉常见的 Markdown 代码块标签
                clean_content = content.replace('```', '').strip()
                return detail, clean_content
            else:
                logging.error(f"响应格式异常: {response_json}")
                return detail, ''
                
        except requests.exceptions.RequestException as e:
            logging.error(f"请求失败: {e}")
            return detail, ''
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            logging.error(f"解析响应失败: {e}, 返回内容: {response.text}")
            return detail, ''

# ==========================================
# 测试代码
# ==========================================
if __name__ == "__main__":
    # 模拟用户输入
    test_messages = [{"role": "user", "content": "你好，请确认你的身份。"}]
    
    # 调用
    detail, result = LLMWrapper.call_gemini(test_messages)
    
    print("\n--- 模型回答 ---")
    print(result)
    print("\n--- 请求详情 ---")
    print(json.dumps(detail, indent=2, ensure_ascii=False))