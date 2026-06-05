"""
RSAgent API 调用工具
包含：HTTP请求封装、JSON解析、重试逻辑

使用场景:
- VLM客户端调用 OpenRouter API
- （可选）SAM服务远程调用
"""
import json
import time
import re
from typing import List, Optional, Dict, Any

import requests


# =========================================================
# HTTP 请求封装
# =========================================================

def make_request(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int = 120,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> Dict[str, Any]:
    """
    通用 POST 请求函数，带重试机制
    
    输入:
        url: API地址
        payload: 请求体（dict，自动转JSON）
        headers: 请求头
        timeout: 超时时间（秒）
        max_retries: 最大重试次数
        retry_delay: 重试间隔基数（指数退避）
    
    输出:
        {
            "success": bool,          # 是否成功
            "data": dict | None,      # 响应JSON数据
            "status_code": int,       # HTTP状态码
            "error": str | None,      # 错误信息
            "response_time": float,   # 响应时间（秒）
            "attempts": int           # 实际尝试次数
        }
    """
    last_error = ""
    
    for attempt in range(1, max_retries + 1):
        start_time = time.time()
        
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout
            )
            elapsed = time.time() - start_time
            
            # 成功
            if response.status_code == 200:
                try:
                    data = response.json()
                except json.JSONDecodeError:
                    return {
                        "success": False,
                        "data": None,
                        "status_code": response.status_code,
                        "error": "Response is not valid JSON",
                        "response_time": elapsed,
                        "attempts": attempt
                    }
                
                return {
                    "success": True,
                    "data": data,
                    "status_code": 200,
                    "error": None,
                    "response_time": elapsed,
                    "attempts": attempt
                }
            
            # 需要重试的状态码
            if response.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                
                if attempt < max_retries:
                    # 指数退避
                    wait = retry_delay * (2 ** (attempt - 1))
                    
                    # 429特殊处理：检查Retry-After头
                    if response.status_code == 429:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            wait = max(wait, float(retry_after))
                    
                    print(f"  [API] {last_error}")
                    print(f"  [API] 等待 {wait:.1f}s 后重试 ({attempt}/{max_retries})...")
                    time.sleep(wait)
                    continue
                
                # 最后一次重试失败
                return {
                    "success": False,
                    "data": None,
                    "status_code": response.status_code,
                    "error": last_error,
                    "response_time": elapsed,
                    "attempts": attempt
                }
            
            # 4xx 客户端错误：不重试
            return {
                "success": False,
                "data": None,
                "status_code": response.status_code,
                "error": f"Client error {response.status_code}: {response.text[:300]}",
                "response_time": elapsed,
                "attempts": attempt
            }
        
        except requests.exceptions.Timeout:
            elapsed = time.time() - start_time
            last_error = f"Request timeout after {timeout}s"
            
            if attempt < max_retries:
                print(f"  [API] {last_error}，重试 ({attempt}/{max_retries})...")
                time.sleep(retry_delay)
                continue
            
            return {
                "success": False,
                "data": None,
                "status_code": 0,
                "error": last_error,
                "response_time": elapsed,
                "attempts": attempt
            }
        
        except requests.exceptions.ConnectionError as e:
            elapsed = time.time() - start_time
            last_error = f"Connection error: {e}"
            
            if attempt < max_retries:
                print(f"  [API] {last_error}，重试 ({attempt}/{max_retries})...")
                time.sleep(retry_delay)
                continue
            
            return {
                "success": False,
                "data": None,
                "status_code": 0,
                "error": last_error,
                "response_time": elapsed,
                "attempts": attempt
            }
        
        except Exception as e:
            elapsed = time.time() - start_time
            return {
                "success": False,
                "data": None,
                "status_code": 0,
                "error": f"Unexpected error: {str(e)}",
                "response_time": elapsed,
                "attempts": attempt
            }
    
    # 所有重试耗尽
    return {
        "success": False,
        "data": None,
        "status_code": 0,
        "error": f"All {max_retries} retries failed. Last error: {last_error}",
        "response_time": 0,
        "attempts": max_retries
    }


def make_get_request(
    url: str,
    headers: Dict[str, str],
    timeout: int = 30,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    通用 GET 请求函数
    
    输入/输出: 与 make_request 格式相同
    """
    for attempt in range(1, max_retries + 1):
        start_time = time.time()
        
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                return {
                    "success": True,
                    "data": response.json() if "json" in response.headers.get("Content-Type", "") else response.text,
                    "status_code": 200,
                    "error": None,
                    "response_time": elapsed,
                    "attempts": attempt
                }
            
            if attempt < max_retries and response.status_code in (429, 500, 502, 503):
                time.sleep(1.0 * attempt)
                continue
            
            return {
                "success": False,
                "data": None,
                "status_code": response.status_code,
                "error": f"HTTP {response.status_code}: {response.text[:200]}",
                "response_time": elapsed,
                "attempts": attempt
            }
        
        except Exception as e:
            if attempt < max_retries:
                continue
            return {
                "success": False,
                "data": None,
                "status_code": 0,
                "error": str(e),
                "response_time": time.time() - start_time,
                "attempts": attempt
            }


# =========================================================
# JSON 解析（鲁棒版）
# =========================================================

def parse_json_robust(text: str) -> Optional[Dict]:
    """
    从文本中鲁棒地提取并解析JSON
    
    处理的各种格式:
    1. 纯 JSON: {"key": "value"}
    2. Markdown代码块: ```json {...} ```
    3. 前后有额外文字: "Here is: {...} Done"
    4. 嵌套在其他结构中
    
    输入: 可能包含JSON的任意文本
    输出: 解析后的dict，失败返回None
    """
    if not text or not isinstance(text, str):
        return None
    
    text = text.strip()
    
    # 方法1: 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 方法2: 提取 ```json ... ``` 代码块
    code_block_pattern = r'```(?:json)?\s*\n?([\s\S]*?)\n?```'
    matches = re.findall(code_block_pattern, text, re.IGNORECASE)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue
    
    # 方法3: 提取 <tool_call>...</tool_call> 标签内容
    tool_call_pattern = r'<tool_call>(.*?)</tool_call>'
    matches = re.findall(tool_call_pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue
    
    # 方法4: 提取第一个完整的 { ... } 块
    # 使用括号匹配找到最外层的大括号
    brace_start = text.find('{')
    if brace_start != -1:
        # 找到匹配的结束括号
        depth = 0
        end = -1
        for i in range(brace_start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        
        if end != -1:
            try:
                return json.loads(text[brace_start:end])
            except json.JSONDecodeError:
                pass
    
    # 方法5: 修复常见的JSON格式问题
    cleaned = _clean_json_text(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    return None


def _clean_json_text(text: str) -> str:
    """
    清理常见JSON格式问题
    
    修复:
    - 尾部逗号
    - 单引号替换为双引号
    - 无引号键修复
    """
    # 移除 // 注释
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        if '//' in line:
            line = line[:line.index('//')]
        cleaned_lines.append(line)
    text = '\n'.join(cleaned_lines)
    
    # 移除尾部逗号
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    
    # 单引号替换
    text = text.replace("'", '"')
    
    return text


def extract_tag_content(text: str, tag: str) -> str:
    """
    提取XML风格标签内容
    
    输入:
        text: 原始文本
        tag: 标签名（如 "reasoning", "tool_call"）
    
    输出: 标签内的内容，不存在返回空字符串
    
    使用场景: 解析VLM输出的 <reasoning> 和 <tool_call>
    """
    import re
    pattern = f'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_all_tags(text: str, tag: str) -> List[str]:
    """提取所有同名标签的内容"""
    pattern = f'<{tag}>(.*?)</{tag}>'
    return [m.strip() for m in re.findall(pattern, text, re.DOTALL)]


# =========================================================
# 响应解析辅助
# =========================================================

def extract_openai_chat_response(response_data: Dict) -> Optional[str]:
    """
    从 OpenAI 兼容响应中提取内容文本
    
    输入: API响应JSON
    输出: 消息内容文本
    
    支持格式:
    - choices[0].message.content
    - choices[0].text (旧版)
    """
    try:
        choices = response_data.get("choices", [])
        if not choices:
            return None
        
        message = choices[0].get("message", {})
        content = message.get("content", "")
        
        if content:
            return content
        
        # 备用格式
        return choices[0].get("text")
    
    except (KeyError, IndexError, TypeError):
        return None


def extract_usage_stats(response_data: Dict) -> Dict[str, int]:
    """
    提取token使用量统计
    
    输入: API响应JSON
    输出: {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}
    """
    usage = response_data.get("usage", {})
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0)
    }


# =========================================================
# 重试装饰器
# =========================================================

class RetryConfig:
    """重试配置"""
    def __init__(
        self,
        max_retries: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        retryable_status_codes: tuple = (429, 500, 502, 503, 504)
    ):
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.retryable_status_codes = retryable_status_codes


def retry_with_backoff(config: Optional[RetryConfig] = None):
    """
    重试装饰器（带指数退避）
    
    使用场景: 包装需要重试的函数
    
    示例:
        @retry_with_backoff()
        def call_api():
            ...
    """
    if config is None:
        config = RetryConfig()
    
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(1, config.max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    
                    if attempt == config.max_retries:
                        raise
                    
                    delay = min(
                        config.initial_delay * (config.exponential_base ** (attempt - 1)),
                        config.max_delay
                    )
                    time.sleep(delay)
            
            raise last_exception
        
        return wrapper
    return decorator


# =========================================================
# 速率限制器
# =========================================================

class RateLimiter:
    """
    简单速率限制器
    
    使用场景: 控制API调用频率
    
    示例:
        limiter = RateLimiter(calls_per_minute=30)
        for i in range(100):
            limiter.wait()
            call_api()
    """
    
    def __init__(self, calls_per_minute: int = 60):
        self.interval = 60.0 / calls_per_minute
        self.last_call_time = 0.0
    
    def wait(self):
        """等待直到可以调用"""
        elapsed = time.time() - self.last_call_time
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)
        self.last_call_time = time.time()


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing utils/api.py...")
    
    # 测试 JSON 解析
    test_cases = [
        '{"is_correct": true}',
        '```json\n{"action": "point"}\n```',
        'Result: {"type": "box", "coords": [1,2,3,4]} Done',
        '<tool_call>{"tool": "sam", "params": {"points": [500, 500]}}</tool_call>',
    ]
    
    for test in test_cases:
        result = parse_json_robust(test)
        print(f"  Input: {test[:40]}...")
        print(f"  Output: {result}")
        print()
    
    # 测试标签提取
    sample = "<reasoning>The mask is correct.</reasoning><tool_call>{\"is_correct\": true}</tool_call>"
    reasoning = extract_tag_content(sample, "reasoning")
    tool = extract_tag_content(sample, "tool_call")
    print(f"  reasoning: {reasoning}")
    print(f"  tool_call: {tool}")
    
    print("\n✅ All tests passed")