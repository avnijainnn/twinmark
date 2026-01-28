"""
Base AI agent module

This module defines a generic BaseAgent for interacting with the OpenAI API.
It supports multiple AI models, retry logic, and concurrent API calls.
"""

# Standard library imports
import os
import random
import time

# Third-party library imports
import yaml
from openai import OpenAI  # OpenAI official client library
from tenacity import retry, wait_fixed, stop_after_attempt  # Retry/backoff utility

# ============================ Global configuration ============================
# Default system prompt
sys_default_prompt = "You are a helpful assistant."


class BaseAgent:
    """Base AI agent class.

    This class centralizes interaction with the OpenAI API and provides a
    unified interface for calling language models. Features include random
    selection among multiple API keys, retry logic, and configurable
    parameters.

    Attributes:
        config: configuration loaded from file
        api_keys: list of API keys
        model_name: configured model name
        base_url: API base URL
        default_system_prompt: default system prompt
        client: OpenAI client instance
    """

    def __init__(
        self, system_prompt=sys_default_prompt, config_path="./config_random/zyf.yaml"
    ):
        """Initialize the AI agent.

        Args:
            system_prompt (str): system prompt defining the agent role/behavior
            config_path (str): path to YAML config containing API keys and model info
        """
        # 获取配置文件的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, config_path)

        # 加载配置文件
        with open(config_path, "r") as config_file:
            self.config = yaml.load(config_file, Loader=yaml.FullLoader)

        # 提取配置信息
        self.api_keys = self.config["api_key"]  # API密钥列表
        self.model_name = self.config["model_name"]  # 模型名称
        self.base_url = self.config["base_url"]  # API基础URL
        self.default_system_prompt = system_prompt  # 默认系统提示词

        # 初始化OpenAI客户端，随机选择一个API密钥
        self.client = OpenAI(
            api_key=random.choice(self.api_keys),  # 从多个密钥中随机选择
            base_url=self.base_url,  # 设置API基础URL
        )

    def __post_process(self, response):
        """
        Post-process OpenAI API response.

        Extracts the generated text and token usage counts from the raw
        API response object and returns a simplified dict.

        Args:
            response: Raw OpenAI API response object

        Returns:
            dict: {'response': <text>, 'total_tokens': <int>}
        """
        return {
            "response": response.choices[0].message.content,  # 提取AI生成的文本内容
            "total_tokens": response.usage.total_tokens,  # 提取总的token使用数量
        }

    @retry(wait=wait_fixed(1000), stop=stop_after_attempt(10))
    def __call_api(
        self,
        messages,
        temperature=0.9,
        max_tokens=8192,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.5,
        **kwargs,
    ):
        """
        Call the OpenAI API and return the raw response.

        This wrapper uses the tenacity retry decorator to retry on failure
        (1 second wait, up to 10 attempts). It forwards messages and model
        parameters to the OpenAI client and returns the raw response object.

        Args:
            messages (list): Conversation message list
            temperature (float): Sampling temperature
            max_tokens (int): Maximum tokens to generate
            top_p (float): Nucleus sampling parameter
            frequency_penalty (float): Frequency penalty
            presence_penalty (float): Presence penalty
            **kwargs: Additional OpenAI parameters

        Returns:
            response: Raw OpenAI API response object

        Raises:
            Exception: Re-raised to trigger retry mechanism
        """
        try:
            # 使用OpenAI客户端发送聊天完成请求
            response = self.client.chat.completions.create(
                model=self.model_name,  # 模型名称
                messages=messages,  # 对话消息
                temperature=temperature,  # 控制输出的创意性
                max_tokens=max_tokens,  # 最大生成长度
                top_p=top_p,  # 核采样参数
                frequency_penalty=frequency_penalty,  # 频率惩罚
                presence_penalty=presence_penalty,  # 存在惩罚
                **kwargs,  # 其他参数
            )
            return response
        except Exception as e:
            # Log API error (do not change runtime message)
            print(f"[API错误] {str(e)}")  # English: prints an API error message, e.g. "[API错误] <error>"
            raise  # re-raise to trigger retry logic

    def get_response(
        self,
        user_input=None,
        system_prompt=None,
        temperature=0.9,
        max_tokens=4096,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.5,
        debug=False,
        messages=None,  # 新增 messages 参数
        **kwargs,
    ):
        """
        获取AI的响应，支持多种输入模式

        该方法是主要的对外接口，支持传入单个用户输入或完整的对话消息列表。
        具有灵活的参数配置和错误处理机制。

        Args:
            user_input (str, optional): 用户输入的文本内容
            system_prompt (str, optional): 系统提示词，默认使用初始化时的提示词
            temperature (float): 温度参数，控制输出的随机性 (0-1)
            max_tokens (int): 最大生成token数量
            top_p (float): 核采样参数 (0-1)
            frequency_penalty (float): 频率惩罚参数 (-2.0-2.0)
            presence_penalty (float): 存在惩罚参数 (-2.0-2.0)
            debug (bool): 是否开启调试模式，会打印响应内容
            messages (list, optional): 完整的对话消息列表
            **kwargs: 其他传递给API的参数

        Returns:
            dict: 包含响应内容和token使用情况的字典，
                  或在出错时返回包含error字段的字典
        """
        try:
            # 使用默认系统提示词（如果未提供）
            if system_prompt is None:
                system_prompt = self.default_system_prompt

            # 初始化消息列表（如果未提供）
            if messages is None:
                messages = []

            # 检查并添加系统提示词（如果不存在）
            if not any(msg["role"] == "system" for msg in messages):
                messages.insert(0, {"role": "system", "content": system_prompt})

            # 添加用户输入到消息列表（如果提供了user_input）
            if user_input is not None:
                messages.append({"role": "user", "content": user_input})

            # 清理kwargs中的messages参数，避免参数冲突
            if "messages" in kwargs:
                kwargs.pop("messages")

            # 调用底层API接口
            response = self.__call_api(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                **kwargs,
            )

            # 处理API响应，提取有用信息
            result = self.__post_process(response)

            # Debug mode: print response in green (runtime message preserved)
            if debug:
                print("\033[92m" + f"[响应] {result['response']}" + "\033[0m")  # English: prints "[响应] <response>" (i.e. "[Response] ...")

            # 返回处理后的结果
            return result

        except Exception as e:
            # Error handling: print error in red (runtime message preserved)
            print("\033[91m" + f"[错误] {str(e)}" + "\033[0m")  # English: prints "[错误] <error>" (i.e. "[Error] ...")
            return {"error": f"Error: {str(e)}"}


# ============================ Module initialization and test ============================
# Record module load start time
start_time = time.time()
start_date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))
print("模块加载开始时间:", start_date)  # English: Module load start time
