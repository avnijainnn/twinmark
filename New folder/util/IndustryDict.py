"""
Industry classification dictionary and stock lookup utilities

This module provides industry classification mappings and helper
functions for looking up stocks by industry. Features include:
- bilingual (Chinese/English) industry mapping dictionaries
- stock lookup by industry
- reverse lookup from stock code to industry/category
- multi-level industry classification support

Highlights:
- support for a 10-category industry taxonomy
- bilingual industry names for internationalization
- robust mapping and error handling

Use cases:
- stock industry queries
- portfolio industry analysis
- sector-rotation strategy support
- risk diversification analysis
"""

# Third-party imports
import pandas as pd

# ============================ Industry Classification Dictionary ============================

# Chinese industry mapping dictionary
# Maps specific sub-industries into the 10 major industry categories
ch = {
    "制造业": [
        "家用电器",  # Home appliance manufacturing
        "半导体",  # Semiconductor chips
        "电气设备",  # Electrical equipment manufacturing
        "工程机械",  # Construction machinery
        "汽车整车",  # Vehicle manufacturing
    ],
    "能源与资源": [
        "煤炭开采",  # Coal mining
        "水力发电",  # Hydropower
        "石油加工",  # Petroleum refining
        "石油开采",  # Oil extraction
        "铜",  # Copper (non-ferrous metals)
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

# English industry mapping dictionary
# Corresponding English mapping for internationalization
eng = {
    "Manufacturing": [  # Manufacturing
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

    Queries the CSV stock profile for all stocks that match the given
    industry and returns a list of (stock_id, name) tuples. Useful for
    sector analysis and portfolio construction.

    Args:
        industry (str): industry name to query (e.g., 'Banking', 'Semiconductor')

    Returns:
        list[tuple]: list of (stock_id, stock_name) tuples

    Raises:
        ValueError: if the industry is not found in the data
        FileNotFoundError: if the CSV file cannot be located
        Exception: for other data processing errors

    Example:
        >>> stocks = get_stocks_by_industry('Banking')
        >>> print(stocks)  # [('SH601398', 'ICBC'), ('SH600036', 'CMB'), ...]

    Notes:
        - Industry string must match the 'industry' column in the CSV
        - Results preserve CSV ordering
    """
    try:
        # Read the stock profile CSV file
        df = pd.read_csv("data/stock_profile.csv")

        # Filter by industry and select stock id and name columns
        filtered_df = df[df["industry"] == industry][["stock_id", "name"]]

        # If no stocks found for the industry, raise an error
        if filtered_df.empty:
            # Runtime message kept in Chinese to preserve backward compatibility
            raise ValueError(f"行业 '{industry}' 在数据中未找到")  # English: Industry '{industry}' not found in data

        # Convert to list of tuples
        result = list(zip(filtered_df["stock_id"], filtered_df["name"]))

        return result

    except FileNotFoundError:
        # Keep the original exception message; add a short English annotation
        raise FileNotFoundError("CSV file 'stock_profile.csv' not found")  # English: CSV file not found
    except Exception as e:
        raise Exception(f"Data processing error: {str(e)}")


def get_stock_industry_and_category(
    stock_code: str,
    profile_path: str = "../data/stock_profile.csv",
) -> dict:
    """
    Get industry and category for a given stock code.

    Performs a reverse lookup from stock code to sub-industry and maps the
    sub-industry into the main 10-category taxonomy.

    Args:
        stock_code (str): stock identifier, e.g., 'SH601398'
        profile_path (str): path to the stock profile CSV

    Returns:
        dict: {'industry': str, 'category': str}
        If not found, returns {'industry': 'Unknown', 'category': 'Other'}

    Example:
        >>> info = get_stock_industry_and_category('SH601398')
        >>> print(info)  # {'industry': 'Banking', 'category': 'Financial Services'}

    Notes:
        - Accepts full stock codes including exchange prefix
        - Uses the Chinese industry dictionary for category matching
    """
    # Load the stock industry/profile data file
    stock_profile = pd.read_csv(profile_path)

    # Lookup the industry information by stock code
    profile = stock_profile[stock_profile["stock_id"] == stock_code]

    if not profile.empty:
        # Found the stock; get the sub-industry name
        industry = profile["industry"].values[0]

        # Match the sub-industry to main category
        for category, industries in ch.items():
            if industry in industries:
                return {"industry": industry, "category": category}

        # If sub-industry not in predefined categories, classify as 'Other'
        return {"industry": industry, "category": "Other"}
    else:
        # Stock code not found: return default classification
        return {"industry": "Unknown", "category": "Other"}


# ============================ Test Example Code ============================
# Example usage (commented out)
# stock_code = "SH601728"  # Example stock code
# result = get_stock_industry_and_category(stock_code)
# print(result)  # Output: {"industry": "specific industry", "category": "main category"}
