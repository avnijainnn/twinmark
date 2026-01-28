"""
Trading system utility functions module

This module provides utility functions and configuration constants
required by the trading system, including:
- data parsing and conversion tools
- YAML/JSON response handling
- logging configuration
- stock indicator mapping dictionaries
- document reranking and data processing utilities
- system initialization helpers

Core features:
- AI response parsing: handle YAML/JSON returned by AI agents
- Safe conversion: string to numeric conversion helpers
- Configuration: stock indicators and industry mappings
- Logging: unified debug and error logging helpers
- Database ops: initialization and cleanup routines
- Reranking: document reranking for relevance

Use cases:
- processing trading decision data
- validating/parsing AI agent responses
- system configuration management
- debugging and logging
- database maintenance operations
"""

# Standard library imports
import json
import logging
import os
import random
import re
import sqlite3
from typing import Dict, List, Optional, Union

# Third-party library imports
import pandas as pd
import requests
import yaml

# Local module imports
from Agent import BaseAgent

# ============================ Global configuration ============================

# Global logger instance (lazy init)
_logger = None

# ============================ JSON Schema configuration ============================

# JSON schema definition for investment decision data
# Used to validate AI agent responses and structure
SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Investment Decision Schema",
    "description": "Schema for investment decisions based on analysis and beliefs.",
    "type": "object",
    "required": ["analysis", "decision", "amount", "target_price", "belief"],
    "properties": {
        "analysis": {
            "type": "object",
            "required": [
                "cited_news",
                "price_analysis",
                "market_trend_sentiment",
                "investor_style",
            ],
            "properties": {
                "cited_news": {
                    "type": "string",
                    "description": "Summary of relevant news or announcements used for analysis.",
                },
                "price_analysis": {
                    "type": "string",
                    "description": "Analysis of price information, including current price and trend.",
                },
                "market_trend_sentiment": {
                    "type": "string",
                    "description": "Assessment of market trends and overall sentiment.",
                },
                "investor_style": {
                    "type": "string",
                    "description": "Description of the investor's style and risk profile.",
                },
            },
        },
        "decision": {
            "type": "object",
            "description": "Investment decision for each stock.",
            "additionalProperties": {"type": "string", "enum": ["buy", "sell", "hold"]},
        },
        "amount": {
            "type": "object",
            "description": "Amount of shares for each stock.",
            "additionalProperties": {"type": "integer", "minimum": 0},
        },
        "target_price": {
            "type": "object",
            "description": "Target price for each stock.",
            "additionalProperties": {"type": "number", "minimum": 0},
        },
        "belief": {
            "type": "object",
            "required": ["market_trend", "market_valuation", "economic_outlook", "market_sentiment", "self_assessment"],
            "properties": {
                "market_trend": {
                    "type": "string",
                    "description": "Belief about the future market trend.",
                },
                "market_valuation": {
                    "type": "string",
                    "description": "Belief about the current market valuation.",
                },
                "economic_outlook": {
                    "type": "string",
                    "description": "Belief about the overall economic outlook.",
                },
                "market_sentiment": {
                    "type": "string",
                    "description": "Belief about the current market sentiment.",
                },
                "self_assessment": {
                    "type": "string",
                    "description": "Self-assessment of the investor's abilities and performance.",
                },
            },
        },
    },
}

# ============================ Stock data path configuration ============================

# Stock profile file paths
STOCK_PROFILE_PATH = "data/stock_profile.csv"  # historical path (fallback)
STOCK_PROFILE_PATH2 = "data/stock_profile.csv"  # current stock profile path

# ============================ Stock profile details (indices) ============================

# Detailed composition for major industry indices. Each entry provides
# a short English description listing representative components and weights
STOCK_PROFILE_DICT = {
    "TLEI": "Transportation & Logistics index: includes COSCO Shipping (SH601919, weight 52.34%) and China Shipbuilding (SH600150, weight 47.66%).",
    "MEI": "Manufacturing index: sample components include LONGi Green Energy (SH601012, 16.51%), Haier Smart Home (SH600690, 15.78%), Sany Heavy Industry (SH600031, 15.29%), NARI Technology (SH600406, 14.6%), SAIC Motor (SH600104, 11.98%), Tongwei (SH600438, 10.92%), Tebian Electric (SH600089, 10.12%), Great Wall Motor (SH601633, 4.8%).",
    "CPEI": "Chemicals & Pharmaceuticals index: includes Hengrui Medicine (SH600276, 45.93%), Wanhua Chemical (SH600309, 28.39%), WuXi AppTec (SH603259, 25.68%).",
    "IEEI": "Infrastructure & Engineering index: includes China State Construction (SH601668, 52.25%), China Railway (SH601390, 27.64%), Power Construction (SH601669, 20.11%).",
    "REEI": "Real Estate index: example component Poly Develop (SH600048, weight 100%).",
    "TSEI": "Travel & Services index: example component China Tourism Group Duty Free (SH601888, weight 100%).",
    "CGEI": "Consumer Goods index: includes Kweichow Moutai (SH600519, 69.18%), Yili (SH600887, 13.13%), Shanxi Fenjiu (SH600809, 7.17%), Haitian Flavouring (SH603288, 5.44%), Pien Tze Huang (SH600436, 5.08%).",
    "TTEI": "Technology & Telecom index: includes SMIC (SH688981, 18.07%), HiSilicon(?), China Telecom (SH601728, 10.21%), China Unicom (SH600050, 9.98%), Advanced Micro devices (sample), China Mobile (SH600941, 9.76%), CNNC (SH601985, 9.05%), Will Semiconductor (SH603501, 8.53%), Kingsoft Office (SH688111, 6.92%), GigaDevice (SH603986, 5.81%).",
    "EREI": "Energy & Resources index: includes Yangtze Power (SH600900, 33.45%), Zijin Mining (SH601899, 25.88%), China Shenhua (SH601088, 13.19%), Sinopec (SH600028, 9.29%), PetroChina (SH601857, 9.12%), Shaanxi Coal (SH601225, 9.07%).",
    "FSEI": "Financial Services index: includes Ping An (SH601318, 22.86%), China Merchants Bank (SH600036, 17.94%), CITIC Securities (SH600030, 11.97%), Industrial Bank (SH601166, 10.47%), ICBC (SH601398, 8.6%), Bank of Communications (SH601328, 8.04%), Agricultural Bank (SH601288, 6.12%), China Taiping (SH601601, 4.63%), Bank of China (SH601988, 4.21%), China Life (SH601628, 2.8%), Postal Savings (SH601658, 2.35%).",
    "CSI300": "CSI 300 index: consists of 300 representative securities from the Shanghai and Shenzhen markets selected for market capitalization and liquidity.",
}

# ============================ Technical indicators configuration ============================

# List of available technical and fundamental indicators
INDICATORS = [
    "name",
    "reg_capital",
    "setup_date",
    "introduction",
    "business_scope",
    "employees",
    "main_business",
    "city",
    "industry",
    "vol_5",
    "vol_10",
    "vol_30",
    "ma_hfq_5",
    "ma_hfq_10",
    "ma_hfq_30",
    "macd_dif_hfq",
    "macd_dea_hfq",
    "macd_hfq",
    "elg_amount_net",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ttm",
]

# ============================ Indicator display mapping ============================

# Mapping from indicator code to English display name (for UI)
MAPPING_DICT = {
    "pe_ttm": "PE (TTM)",
    "pb": "Price-to-Book (PB)",
    "ps_ttm": "PS (TTM)",
    "dv_ttm": "Dividend Yield (TTM)",
    "vol_5": "5-day Average Volume",
    "vol_10": "10-day Average Volume",
    "vol_30": "30-day Average Volume",
    "ma_hfq_10": "10-day MA (adjusted)",
    "ma_hfq_30": "30-day MA (adjusted)",
    "ma_hfq_5": "5-day MA (adjusted)",
    "macd_hfq": "MACD Histogram (adjusted)",
    "macd_dea_hfq": "MACD Signal (adjusted)",
    "macd_dif_hfq": "MACD DIF (adjusted)",
    "elg_amount_net": "Net Inflow (Large Orders)",
    "ts_code": "Stock Code",
    "stock_id": "Stock Code",
    "reg_capital": "Registered Capital",
    "setup_date": "Inception Date",
    "introduction": "Company Introduction",
    "business_scope": "Business Scope",
    "employees": "Number of Employees",
    "main_business": "Main Business",
    "city": "City",
    "name": "Company Name",
    "industry": "Industry",
}

# ============================ Indicator categories by strategy ============================

# Group indicators by investor strategy to present relevant metrics
MAPPING_INDICATORS = {
    "Fundamental": ["pe_ttm", "pb", "ps_ttm", "dv_ttm"],
    "Technical": [
        "vol_5",
        "vol_10",
        "vol_30",
        "ma_hfq_5",
        "ma_hfq_10",
        "ma_hfq_30",
        "macd_dif_hfq",
        "macd_dea_hfq",
        "macd_hfq",
        "elg_amount_net",
    ],
    "Macro": [
        "reg_capital",
        "setup_date",
        "introduction",
        "business_scope",
        "employees",
        "main_business",
        "city",
        "industry",
    ],
    "Hybrid": [
        "pe_ttm",
        "pb",
        "ps_ttm",
        "dv_ttm",
        "vol_5",
        "vol_10",
        "vol_30",
        "ma_hfq_5",
        "ma_hfq_10",
        "ma_hfq_30",
        "macd_dif_hfq",
        "macd_dea_hfq",
        "macd_hfq",
        "elg_amount_net",
    ],
}

# Simplified indicator categories for quick analysis
MAPPING_INDICATORS2 = {
    "Fundamental": ["pe_ttm", "pb"],  # core valuation indicators
    "Technical": [
        "vol_5",
        "vol_10",
        "vol_30",
        "ma_hfq_5",
        "ma_hfq_10",
        "elg_amount_net",
    ],  # core technical indicators
}

# Standard indicator categories for regular analysis
MAPPING_INDICATORS3 = {
    "Fundamental": ["pe_ttm", "pb", "ps_ttm", "dv_ttm"],  # full valuation indicators
    "Technical": [
        "vol_5",
        "vol_10",
        "vol_30",
        "ma_hfq_5",
        "ma_hfq_10",
        "elg_amount_net",
    ],  # commonly used technical indicators
}

# ============================ Index code mapping ============================

# Forward mapping: code -> English index name
GO = {
    "YF01": "Transportation & Logistics Index",
    "YF02": "Manufacturing Index",
    "YF03": "Chemicals & Pharmaceuticals Index",
    "YF04": "Infrastructure & Engineering Index",
    "YF05": "Real Estate Index",
    "YF06": "Travel & Services Index",
    "YF07": "Consumer Goods Index",
    "YF08": "Technology & Telecom Index",
    "YF09": "Energy & Resources Index",
    "YF10": "Financial Services Index",
}

# Reverse mapping: English name -> code
BACK = {v: k for k, v in GO.items()}


def convert_str_to_number(value):
    """
    Safely convert a string to a number.

    This helper attempts to convert input values returned by AI agents
    or other external sources into numeric types. If conversion fails,
    it returns None instead of raising an exception.

    Behavior:
    1. If the input is already a numeric type, return it unchanged.
    2. If the input is a string, try to parse it as a float.
    3. On failure return None to avoid crashing the caller.

    Args:
        value: The value to convert (str, int, or float).

    Returns:
        float or int or None: The converted numeric value, or None on failure.

    Notes:
        - Floats are preferred to preserve precision.
        - Designed for robust handling of uncertain AI output formats.
    """
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
                # Try converting to float
            return float(value)
        except ValueError:
                # If conversion fails, return None
            return None
    return None


def preprocess_stock_decisions(stock_decisions: dict) -> dict:
    """
    Preprocess and normalize stock decision data.

    Convert string-encoded numeric fields returned by AI agents into
    standard numeric types so downstream calculations behave correctly.

    Steps:
    1. Iterate all stock decisions.
    2. Convert list-form decisions into a dict if necessary.
    3. Convert numeric fields (e.g., positions, target prices) to numbers.
    4. Update the decisions structure in place.

    Args:
        stock_decisions (dict): Raw decisions mapping from stock -> decision

    Returns:
        dict: Normalized stock decisions with numeric fields converted.

    Note:
        - Handles fields: `cur_position`, `target_position`, `target_price`.
        - Uses safe conversion; conversion failures become None.
        - Supports both list and dict input formats.
    """
    for stock_code, decision_list in stock_decisions.items():
        # Convert decision_list to a dictionary
        decision_dict = {}
        for item in decision_list:
            if isinstance(item, dict):
                decision_dict.update(item)

        # Convert `cur_position`, `target_position` and `target_price`
        for field in ["cur_position", "target_position", "target_price"]:
            if field in decision_dict:
                decision_dict[field] = convert_str_to_number(decision_dict[field])

        # Update the decision information with the normalized dictionary
        stock_decisions[stock_code] = decision_dict

    return stock_decisions


def parse_response_yaml(
    response: str,
    max_retries: int = 3,
    log_dir: str = "./",
    debug: bool = False,
    prompt: str = None,
) -> Union[Dict, List[Dict]]:
    """
    Parse YAML content returned by an AI agent with auto-repair.

    This function extracts YAML (including fenced ```yaml blocks),
    pre-processes common formatting issues, and attempts to parse the
    YAML. If parsing fails, it can ask an AI agent to suggest a corrected
    YAML and retry a limited number of times.

    Args:
        response: Raw text returned by the AI agent.
        max_retries: Maximum number of repair attempts (default 3).
        log_dir: Directory to write parse error logs to.
        debug: If True, print debug information to stdout.
        prompt: Optional extra instruction to provide to the fixer agent.

    Returns:
        Parsed Python object (dict or list) on success.

    Raises:
        ValueError: If parsing fails after the allowed retries.
    """
    # Ensure the log directory exists (commented out by default)
    # os.makedirs(log_dir, exist_ok=True)

    # Error log file path (record only error message and failed YAML content)
    # parse_error_log = os.path.join(log_dir, "parse_error.log")

    # Create a dedicated logger for parse errors (commented out)
    # error_logger = logging.getLogger("parse_error_logger")
    # error_logger.setLevel(logging.ERROR)
    # file_handler = logging.FileHandler(parse_error_log, mode='a', encoding='utf-8')
    # file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    # error_logger.addHandler(file_handler)

    fixAgent = BaseAgent(config_path="./config/api.yaml")
    retries = 0

    while retries <= max_retries:
        # Try to extract the content inside ```yaml fenced blocks
        yaml_match = re.search(r"```yaml\s*([\s\S]*?)\s*```", response, re.DOTALL)
        if yaml_match:
            yaml_content = yaml_match.group(1)
        else:
            # If no ```yaml block found, assume the entire response is YAML
            yaml_content = response

        try:
            # Parse YAML content
            yaml_content = preprocess_yaml(yaml_content)
            parsed_yaml = yaml.safe_load(yaml_content)

            # Normalize keys to lowercase (if dict)
            if isinstance(parsed_yaml, dict):
                parsed_yaml = {k: v for k, v in parsed_yaml.items()}
            elif isinstance(parsed_yaml, list):
                parsed_yaml = [
                    {k: v for k, v in item.items()} if isinstance(item, dict) else item
                    for item in parsed_yaml
                ]

            return parsed_yaml
        except yaml.YAMLError as e:
            # If debug mode is enabled, print error information
            if debug:
                print(f"\033[91mYAML Parse Error: {str(e)}\033[0m")
                print(f"Original Input: {yaml_content}")

            if retries == max_retries:
                # Log parse error: record only the error message and the raw YAML
                print_debug(
                    f"Failed to parse YAML after {max_retries} retries.\n"
                    f"Error: {str(e)}\n"
                    f"Original YAML:\n{yaml_content}\n",
                    debug=True,
                )
                raise ValueError(f"Failed to parse YAML after {max_retries} retries.")

            # Call fixAgent to repair YAML content (without printing debug info)
            response = fixAgent.get_response(
                user_input=(
                    f"Fix the following YAML content which failed to parse with error: {str(e)}\n\n"
                    f"{yaml_content}\n\n"
                    "Please ensure that all existing keys are preserved in the corrected YAML."
                    f"\n{prompt if prompt is not None else ''}\n"
                    "The corrected YAML should be wrapped in a ```yaml code block like this:\n"
                    "```yaml\n"
                    "key: value\n"
                    "```"
                ),
                system_prompt=None,
                temperature=0.0,
            )
            response = response.get("response")
            retries += 1

    raise ValueError(f"Failed to parse YAML after {max_retries} retries.")


def preprocess_yaml(yaml_content: str) -> str:
    """
    Preprocess the YAML content to clean up the string following the keyword 'reason'.
    Removes problematic characters like newlines, extra spaces after 'reason:', and all quotes.

    Args:
        yaml_content (str): The raw YAML content as a string.

    Returns:
        str: The processed YAML content as a string.
    """

    def clean_reason(match):
        # Extract the matched reason string and clean it
        reason_content = match.group(1)
        # Remove newlines, tabs, and strip extra spaces
        cleaned_reason = " ".join(reason_content.split())
        return f"reason: {cleaned_reason}"

    # Regex to find 'reason:' followed by any content and clean it
    yaml_content = re.sub(r"reason:\s*(.*)", clean_reason, yaml_content)

    # Replace all kinds of quotes (both Chinese and English) with an empty string
    yaml_content = re.sub(r'[“”""]', "", yaml_content)

    return yaml_content


def parse_response_json(
    response: str, max_retries: int = 3, log_file: str = "logs/parse_error.log"
) -> Union[Dict, List[Dict]]:
    """
    Parse JSON content returned by an LLM, with optional auto-repair.

    Attempts to extract fenced ```json blocks, preprocess common
    punctuation issues, and decode into Python objects. On failure,
    it can call a fixer agent to correct malformed JSON and retry.

    Args:
        response: Raw text returned by the LLM.
        max_retries: Maximum number of repair attempts.
        log_file: Path to write parse error logs.

    Returns:
        A dict or a list of dicts parsed from JSON.

    Raises:
        ValueError: If parsing fails after the allowed retries.
    """
    fixAgent = BaseAgent()
    retries = 0

    while retries <= max_retries:
        # Try to extract the content inside ```json fenced blocks
        json_match = re.search(r"```json\s*(\[.*?\]|{.*?})\s*```", response, re.DOTALL)
        if json_match:
            json_content = json_match.group(1)
        else:
            # If no ```json block found, assume the entire response is JSON
            json_content = response

        # Preprocess JSON content
        json_content = preprocess_json(json_content)

        try:
            # Parse JSON content
            parsed_json = json.loads(json_content)

            # Normalize keys to lowercase (if dict)
            if isinstance(parsed_json, dict):
                parsed_json = {k.lower(): v for k, v in parsed_json.items()}
            elif isinstance(parsed_json, list):
                # If it's a list, ensure each element is a dict and normalize keys to lowercase
                parsed_json = [
                    (
                        {k.lower(): v for k, v in item.items()}
                        if isinstance(item, dict)
                        else item
                    )
                    for item in parsed_json
                ]

            return parsed_json
        except json.JSONDecodeError as e:
            # Only print error and the original input when parsing fails
            print(f"\033[91mJSON Decode Error: {str(e)}\033[0m")
            print(f"Original Input: {response}")

            if retries == max_retries:
                # 记录错误日志
                logging.basicConfig(
                    filename=log_file,
                    level=logging.ERROR,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
                logging.error(
                    f"Failed to parse JSON after {max_retries} retries.\n"
                    f"Error: {str(e)}\n"
                    f"Original Input: {response}"
                )
                raise ValueError(f"Failed to parse JSON after {max_retries} retries.")

            # Call fixAgent to repair JSON content (without printing debug info)
            response = fixAgent.get_response(
                user_input=(
                    f"Fix the following JSON content which failed to parse with error: {str(e)}\n\n"
                    f"{json_content}\n\n"
                    "Please ensure that all existing keys are preserved in the corrected JSON."
                ),
                system_prompt=None,
                temperature=0.0,
            ).get("response")
            retries += 1

    raise ValueError(f"Failed to parse JSON after {max_retries} retries.")


def preprocess_json(json_content: str) -> str:
    json_content = re.sub(r"[“”]", '"', json_content)
    json_content = re.sub(r"，", ",", json_content)
    json_content = re.sub(r"\s+", " ", json_content).strip()
    # json_content = re.sub(r'[‘’]', "'", json_content)
    # json_content = re.sub(r'。', '.', json_content)
    # json_content = re.sub(r'：', ':', json_content)
    # json_content = re.sub(r'；', ';', json_content)
    # json_content = re.sub(r'？', '?', json_content)
    # json_content = re.sub(r'！', '!', json_content)
    # json_content = re.sub(r'（', '(', json_content)
    # json_content = re.sub(r'）', ')', json_content)
    return json_content


def print_debug(message: str, debug: bool, log_dir: str = "logs"):
    """
    Print debug messages when debug mode is enabled.

    This helper prints messages in blue (ANSI color) when `debug` is True.
    Kept simple to avoid heavy logging setup for lightweight scripts.

    Args:
        message: The debug message to print.
        debug: Whether debug mode is active.
        log_dir: Reserved for future use (kept for API compatibility).
    """
    if debug:
        print(f"\033[94m{message}\033[0m")


def setup_logger(
    log_file: str = "logs/simulation_debug.log", debug: bool = False
) -> logging.Logger:
    """
    Configure and return a named logger for simulation debug output.

    Creates a logger that writes to `log_file` and optionally to the
    console when `debug` is True. Uses a module-global `_logger` to
    ensure a single shared instance.

    Args:
        log_file: Path to the log file.
        debug: Whether to also log to the console.

    Returns:
        Configured `logging.Logger` instance.
    """
    global _logger

    # If logger is already configured, return it
    if _logger is not None:
        return _logger

    # Configure log format
    log_format = "%(asctime)s - %(levelname)s - %(message)s"

    # Create a dedicated logger instance
    _logger = logging.getLogger("print_debug_logger")
    _logger.setLevel(logging.INFO)  # set log level to INFO

    # Clear existing handlers to avoid duplicates
    _logger.handlers.clear()

    # Ensure the log directory exists
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Add a file handler so logs are written to the file
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(log_format))
    _logger.addHandler(file_handler)

    # Add a console handler when debug is True
    if debug:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter(log_format))
        _logger.addHandler(stream_handler)

    return _logger


# def print_debug(message: str, debug: bool, log_dir: str = "logs"):
#     """
#     使用独立的日志记录器记录日志，并在 debug 为 True 时在终端显示。

#     Args:
#         message (str): 要记录和显示的日志消息。
#         debug (bool): 是否在终端显示日志。
#         log_dir (str): 日志文件的目录。默认为 "logs"。
#     """
#     # 配置独立的日志记录器
#     log_file = os.path.join(log_dir, "simulation_debug.log")
#     logger = setup_logger(log_file=log_file, debug=debug)

#     # 记录日志
#     logger.info(message)


def merge_nested_lists(dict1, dict2):

    # Create result dict, start by copying non-`data` fields from dict1
    result = dict1.copy()

    # Special handling for merging the `data` field
    if "data" in dict1 and "data" in dict2:
        # Use date as the matching key
        merged_data = []

        # Create maps keyed by date
        dict1_map = {item["date"]: item for item in dict1["data"]}
        dict2_map = {item["date"]: item for item in dict2["data"]}

        # Merge all unique dates
        all_dates = sorted(set(dict1_map.keys()) | set(dict2_map.keys()))

        for date in all_dates:
            # Merge data for the matching date
            merged_dict = dict1_map.get(date, {}).copy()
            merged_dict.update(dict2_map.get(date, {}))
            merged_data.append(merged_dict)

        result["data"] = merged_data

    # Update other non-`data` fields
    result.update({k: v for k, v in dict2.items() if k != "data"})

    return result


# TODO


def convert_values_to_float(decision_args):
    try:
        if "stock_decisions" in decision_args:
            # Handle possible nested dict situation
            stock_decisions = decision_args["stock_decisions"]
            if isinstance(stock_decisions, dict):
                # If `stock_decisions` is already a dict
                for stock_id, decision in stock_decisions.items():
                                    if isinstance(decision, dict):
                                        # Convert numeric-like values to floats
                                        for key in ["trading_position", "target_price"]:
                                            if key in decision:
                                                try:
                                                    decision[key] = float(decision[key])
                                                except (ValueError, TypeError):
                                                    # Runtime message kept in original language for compatibility.
                                                    # English: Unable to convert {stock_id}'s {key} value to float
                                                    print(f"无法转换 {stock_id} 的 {key} 值为float")
            elif isinstance(stock_decisions, set):
                # If `stock_decisions` is a set, convert to a dict
                stock_dict = stock_decisions.pop() if stock_decisions else {}
                if isinstance(stock_dict, dict):
                    for stock_id, decision in stock_dict.items():
                        if isinstance(decision, dict):
                            for key in ["trading_position", "target_price"]:
                                if key in decision:
                                    try:
                                        decision[key] = float(decision[key])
                                    except (ValueError, TypeError):
                                        # Runtime message kept in original language for compatibility.
                                        # English: Unable to convert {stock_id}'s {key} value to float
                                        print(f"无法转换 {stock_id} 的 {key} 值为float")
                    decision_args["stock_decisions"] = stock_dict

        return decision_args
    except Exception as e:
        # Runtime message kept in original language for compatibility.
        # English: Generated positions and target prices must be numeric
        raise ValueError(f"生成的持仓和目标价格必须是数字")


def rerank_documents(query, documents, timelines, top_n=2):
    """
    Re-rank documents by relevance using an external reranking API.

    This function calls a configured reranker service to improve the
    ordering of search results (e.g., news retrieval) based on the
    provided query. It loads configuration, constructs a request,
    calls the service, and returns the top-n most relevant docs.

    Process:
    1. Load reranker.yaml configuration
    2. Build API request payload
    3. Call the reranking service
    4. Parse ranking results
    5. Return the most relevant documents

    Args:
        query (str): Query text used to compute relevance
        documents (list): List of document contents to rerank
        timelines (list): Corresponding timestamps for documents
        top_n (int): Number of top results to return (default 2)

    Returns:
        tuple: (selected_docs, selected_times) reranked documents and times

    Note:
        - Requires a configured `reranker.yaml` file
        - Supports random selection among multiple API keys
        - Results are returned from highest to lowest relevance
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "../config/reranker.yaml")
    with open(config_path, "r") as config_file:
        config = yaml.load(config_file, Loader=yaml.FullLoader)
    api_key = random.choice(config["api_key"])
    model_name = config["model_name"]
    base_url = config["base_url"]

    payload = {
        "model": model_name,
        "query": query,
        "documents": documents,
        "top_n": top_n,
        "return_documents": False,
        "max_chunks_per_doc": 1024,
        "overlap_tokens": 80,
    }

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    response = requests.request("POST", base_url, json=payload, headers=headers)
    results = response.json()["results"]

    # 返回top_n个结果
    selected_docs = []
    selected_times = []
    for result in results[:top_n]:
        idx = result["index"]
        selected_docs.append(documents[idx])
        selected_times.append(timelines[idx])

    return selected_docs, selected_times


async def rerank_documents_async(query, documents, timelines, top_n=2):
    """
    Asynchronously rerank documents using the configured reranker model.

    Args:
        query (str): Query text
        documents (list): Documents to rerank
        timelines (list): Corresponding timestamps
        top_n (int): Number of top results to return

    Returns:
        tuple: (selected_docs, selected_times) reranked documents and times
    """
    import aiohttp

    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "../config/reranker.yaml")
    with open(config_path, "r") as config_file:
        config = yaml.load(config_file, Loader=yaml.FullLoader)
    api_key = random.choice(config["api_key"])
    model_name = config["model_name"]
    base_url = config["base_url"]

    payload = {
        "model": model_name,
        "query": query,
        "documents": documents,
        "top_n": top_n,
        "return_documents": False,
        "max_chunks_per_doc": 1024,
        "overlap_tokens": 80,
    }

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(
                base_url, json=payload, headers=headers
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise aiohttp.ClientError(
                        f"API request failed with status {response.status}: {error_text}"
                    )

                results = await response.json()
                results = results["results"]

                # 返回top_n个结果
                selected_docs = []
                selected_times = []
                for result in results[:top_n]:
                    idx = result["index"]
                    selected_docs.append(documents[idx])
                    selected_times.append(timelines[idx])

                return selected_docs, selected_times

        except aiohttp.ClientError as e:
            print(f"Error during reranking request: {str(e)}")
            # 发生错误时返回原始文档的前top_n个
            return documents[:top_n], timelines[:top_n]


def init_system(current_date: pd.Timestamp, db_path: str, forum_db: str) -> None:
    """
    Initialize trading system state by removing future-dated records.

    This function removes any database records that are dated on or after
    `current_date` to ensure historical simulation consistency. It prevents
    leakage of future information into past simulations.

    Scope of cleanup:
    1. Trading system database:
       - `Profiles`: user profile records
       - `StockData`: market data
       - `TradingDetails`: trade history records
    2. Forum database:
       - `posts`: forum posts
       - `reactions`: user interactions
       - `post_references`: repost/reference relationships

    Args:
        current_date (pd.Timestamp): simulation date; records on/after this
            date will be removed
        db_path (str): path to the trading system SQLite database
        forum_db (str): path to the forum SQLite database

    Raises:
        ValueError: raised when expected tables are missing or DB operations fail

    Notes:
        - Operations are executed inside transactions for consistency.
        - Detailed cleanup statistics are printed.
        - Supports rollback on error.
        - Verifies that required tables exist before deleting.
    """

    # Convert date to string formats used in DB queries
    date_str = current_date.strftime("%Y-%m-%d")
    date_time_str = current_date.strftime("%Y-%m-%d 00:00:00")

    try:
        # 清理交易系统数据库
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN TRANSACTION")

            try:
                # 清理 Profiles 表
                cursor.execute(
                    """
                    DELETE FROM Profiles 
                    WHERE created_at >= ?
                """,
                    (date_time_str,),
                )
                profiles_deleted = cursor.rowcount

                cursor.execute(
                    """
                    DELETE FROM StockData 
                    WHERE date >= ?
                """,
                    (date_str,),
                )
                stock_data_deleted = cursor.rowcount

                cursor.execute(
                    """
                    DELETE FROM TradingDetails 
                    WHERE date_time >= ?
                """,
                    (date_str,),
                )
                trading_details_deleted = cursor.rowcount

                conn.commit()
                print(f"\n=== Trading system data check ({date_str}) ===")
                print(
                    f"Profiles: {'no cleanup needed' if profiles_deleted == 0 else f'deleted {profiles_deleted} records'}"
                )
                print(
                    f"StockData: {'no cleanup needed' if stock_data_deleted == 0 else f'deleted {stock_data_deleted} records'}"
                )
                print(
                    f"TradingDetails: {'no cleanup needed' if trading_details_deleted == 0 else f'deleted {trading_details_deleted} records'}"
                )
                print("===================\n")

            except Exception as e:
                conn.rollback()
                raise e

        # 清理论坛数据库
        with sqlite3.connect(forum_db) as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN TRANSACTION")

            try:
                # 检查表是否存在
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='post_references'"
                )
                if not cursor.fetchone():
                    raise ValueError("Required table 'post_references' is missing. Please check database initialization.")

                # 清理 post_references 表
                cursor.execute(
                    """
                    DELETE FROM post_references 
                    WHERE created_at >= ?
                """,
                    (date_time_str,),
                )
                references_deleted = cursor.rowcount

                # 清理 posts 表
                cursor.execute(
                    """
                    DELETE FROM posts 
                    WHERE created_at >= ?
                """,
                    (date_time_str,),
                )
                posts_deleted = cursor.rowcount

                # 清理 reactions 表
                cursor.execute(
                    """
                    DELETE FROM reactions 
                    WHERE created_at >= ?
                """,
                    (date_time_str,),
                )
                reactions_deleted = cursor.rowcount

                conn.commit()
                print(f"=== Forum data check ({date_str}) ===")
                print(
                    f"post_references: {'no cleanup needed' if references_deleted == 0 else f'deleted {references_deleted} records'}"
                )
                print(
                    f"posts: {'no cleanup needed' if posts_deleted == 0 else f'deleted {posts_deleted} records'}"
                )
                print(
                    f"reactions: {'no cleanup needed' if reactions_deleted == 0 else f'deleted {reactions_deleted} records'}"
                )
                print("===================\n")

            except Exception as e:
                conn.rollback()
                raise e

    except Exception as e:
        raise ValueError(f"Error initializing system: {str(e)}")
