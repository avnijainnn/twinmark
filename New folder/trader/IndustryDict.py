"""
Industry classification dictionaries and stock lookup utilities

This module provides an industry classification system and helper functions
to query stocks by industry. It includes Chinese<->English mapping dictionaries,
stock-to-industry lookup utilities, and a two-level classification scheme.

Features:
- Ten top-level industry categories
- Bilingual industry name support (Chinese/English)
- Flexible stock-industry mapping queries
- Error handling and basic validation

Use cases:
- Query stocks by industry
- Portfolio industry analysis
- Industry-rotation strategy tools
- Risk diversification checks
"""

# 第三方库导入
import pandas as pd

# ============================ 行业分类字典 ============================

# Chinese industry classification dictionary
# Maps fine-grained sub-industries to 10 major industry categories
ch = {
    "制造业": [
        "家用电器",  # 家电制造行业
        "半导体",  # 半导体芯片行业
        "电气设备",  # 电气设备制造
        "工程机械",  # 工程机械设备
        "汽车整车",  # 汽车制造业
    ],
    "能源与资源": [
        "煤炭开采",  # 煤炭采掘业
        "水力发电",  # 水电能源
        "石油加工",  # 石油炼化
        "石油开采",  # 石油勘探开采
        "铜",  # 有色金属铜
    ],
    "金融服务": ["银行", "证券", "保险"],  # 银行业  # 证券业  # 保险业
    "消费品": [
        "白酒",  # 白酒制造
        "乳制品",  # 乳制品加工
        "食品",  # 食品加工
        "中成药",  # 中成药制造
    ],
    "科技与通信": [
        "半导体",  # 半导体技术
        "软件服务",  # 软件开发服务
        "电信运营",  # 电信运营商
        "新型电力",  # 新能源电力
    ],
    "交通与运输": ["水运", "船舶"],  # 水上运输  # 船舶制造
    "房地产": ["全国地产"],  # 房地产开发
    "旅游与服务": ["旅游服务"],  # 旅游服务业
    "化工与制药": ["化工原料", "化学制药"],  # 化工原料  # 化学制药
    "基础设施与工程": ["建筑工程"],  # 建筑工程
}

# English industry classification mapping
# English-side mapping corresponding to `ch`, used for i18n and English APIs
eng = {
    "Manufacturing": [  # 制造业
        "家用电器",
        "半导体",
        "电气设备",
        "工程机械",
        "汽车整车",
        "建筑工程",
    ],
    "Energy and Resources": [  # 能源与资源
        "煤炭开采",
        "水力发电",
        "石油加工",
        "石油开采",
        "铜",
    ],
    "Financial Services": ["银行", "证券", "保险"],  # 金融服务
    "Consumer Goods": ["白酒", "乳制品", "食品", "中成药"],  # 消费品
    "Technology and Communication": [  # 科技与通信
        "半导体",
        "软件服务",
        "电信运营",
        "新型电力",
    ],
    "Transportation and Logistics": ["水运", "船舶"],  # 交通与运输
    "Real Estate": ["全国地产"],  # 房地产
    "Tourism and Services": ["旅游服务"],  # 旅游与服务
    "Chemical and Pharmaceuticals": ["化工原料", "化学制药"],  # 化工与制药
    "Infrastructure and Engineering": ["建筑工程"],  # 基础设施与工程
}


def get_stocks_by_industry(industry: str) -> list:
    """
    Get all stocks for a given industry name.

    Queries `data/stock_profile.csv` for rows matching `industry` and returns a
    list of (stock_id, name) tuples. Primarily used for industry analysis and
    portfolio construction.

    Args:
        industry (str): Industry name to query (e.g. '银行', '半导体')

    Returns:
        list[tuple]: List of (stock_id, name) tuples

    Raises:
        ValueError: If the industry is not found in the dataset
        FileNotFoundError: If the CSV file is missing
        Exception: For other data processing errors

    Note:
        - Industry must match the `industry` column in the CSV exactly
        - Results are returned in the CSV's row order
    """
    try:
        # Read stock profile CSV
        df = pd.read_csv("data/stock_profile.csv")

        # Filter by industry and select id/name columns
        filtered_df = df[df["industry"] == industry][["stock_id", "name"]]

        # Check if any stocks were found
        if filtered_df.empty:
            raise ValueError(f"行业 '{industry}' 在数据中未找到")  # English: Industry not found

        result = list(zip(filtered_df["stock_id"], filtered_df["name"]))

        return result

    except FileNotFoundError:
        # Keep runtime message unchanged; add English comment
        raise FileNotFoundError("CSV文件 'stock_profile.csv' 未找到")  # English: CSV 'stock_profile.csv' not found
    except Exception as e:
        raise Exception(f"数据处理错误: {str(e)}")  # English: Data processing error


def get_stock_industry_and_category(
    stock_code: str,
    profile_path: str = "data/stock_profile.csv",
) -> dict:
    """
    Lookup detailed industry and top-level category for a stock code.

    Returns a dict with `industry` (fine-grained) and `category` (top-level).
    If the stock code is not found, returns {"industry": "未知", "category": "其他"}.

    Args:
        stock_code (str): Stock code, e.g. 'SH601398'
        profile_path (str): Path to stock profile CSV

    Returns:
        dict: {'industry': str, 'category': str}

    Notes:
        - Supports full stock code formats with exchange prefix
        - Matches categories using the Chinese classification dictionary
    """
    # 加载股票行业数据文件
    stock_profile = pd.read_csv(profile_path)

    # 根据股票代码查找对应的行业信息
    profile = stock_profile[stock_profile["stock_id"] == stock_code]

    if not profile.empty:
        # Found the stock; get the fine-grained industry
        industry = profile["industry"].values[0]

        # Match the fine-grained industry to a top-level category
        for category, industries in ch.items():
            if industry in industries:
                return {"industry": industry, "category": category}

        # If industry not in predefined categories, classify as '其他'
        return {"industry": industry, "category": "其他"}
    else:
        # Stock code not found; return default classification
        return {"industry": "未知", "category": "其他"}


# ============================ Example usage (commented) ============================
# Example:
# stock_code = "SH601728"
# result = get_stock_industry_and_category(stock_code)
# print(result)  # e.g. {"industry": "银行", "category": "金融服务"}
