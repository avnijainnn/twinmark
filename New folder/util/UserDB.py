"""
User database management and social network analysis module

This module manages user database operations including profile queries,
trading record analysis, social network graph construction, and related
utilities. It serves as the core user data management component of the
trading simulation system.

Core features:
- User profile management: basic info, investment preferences, trade history
- Trading record analysis: statistics and behavioral analysis of trades
- Social graph construction: build user relation graphs based on similarity
- Graph utilities: save/load/update/visualize network graphs
- Industry analysis: statistics on users' preferred industries

Technical highlights:
- Scalable processing for large user datasets
- Complex network analysis using NetworkX
- Time-decay similarity computations
- Cached graph operations for performance
- Visualization helpers for network graphs

Use cases:
- User behavior analysis
- Investment preference modeling
- Social influence and contagion studies
- Recommendation system support
- Risk propagation analysis
"""

# Standard library imports
import datetime
import json
import os
import pickle
import random
import sqlite3
from collections import defaultdict
from datetime import datetime
from typing import Optional

# Third-party library imports
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

# Local module imports
from . import IndustryDict

# ============================ Global configuration ============================

# Default user database path
DB_PATH = "data/sys_100.db"


def get_top_industry_and_category(user_id, db_path=DB_PATH):
    """
    Get the user's most frequently traded industry and its category

    This function analyzes a user's historical trading records to identify
    the industry they trade most frequently and returns both Chinese and
    English category labels when available.

    Args:
        user_id (str): user identifier
        db_path (str): path to the database file (defaults to DB_PATH)

    Returns:
        tuple: (top_industry, category_ch, category_eng)
            - top_industry (str): most frequently traded industry
            - category_ch (str): industry category (Chinese label if available)
            - category_eng (str): industry category (English label if available)
        Returns (None, None, None) if the user has no trading records.

    Notes:
        - The statistic is based on trade frequency (not trade volume).
        - Uses the `IndustryDict` module for category mapping.
        - Returns only the single industry with the highest trade count.
    """

    def find_category_ch(industry):
        for category, industries in IndustryDict.ch.items():
            if industry in industries:
                return category
        return "未知类别"  # English: "Unknown category"

    def find_category_eng(industry):
        for category, industries in IndustryDict.eng.items():
            if industry in industries:
                return category
        return "Unknown"

    # Connect to the database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Query user's trading records and associated industries
    query = """
    SELECT industry, COUNT(industry) AS count
    FROM TradingDetails
    WHERE user_id = ?
    GROUP BY industry
    ORDER BY count DESC
    LIMIT 1
    """
    cursor.execute(query, (user_id,))
    result = cursor.fetchone()

    # If there are no trading records, return None
    if result is None:
        return None, None, None

    # Get the industry and its categories
    top_industry, _ = result
    category_ch = find_category_ch(top_industry)
    category_eng = find_category_eng(top_industry)
    conn.close()
    return top_industry, category_ch, category_eng


def get_user_profile(
    user_id: str, db_path: str = DB_PATH, created_at: str = None
) -> dict:
    """
    Retrieve a user's full profile information

    This function queries the database for a user's profile at a specified
    timestamp and returns comprehensive information including basic fields,
    behavioral features, holdings, and performance metrics.

    Data handling features:
    1. Automatic parsing of JSON fields stored as strings
    2. Robust handling of text encoding
    3. Graceful fallback when JSON parsing fails (preserve original value)
    4. Return all available fields for completeness

    Args:
        user_id (str): unique user identifier
        db_path (str): path to the database file (defaults to DB_PATH)
        created_at (str): timestamp to query (format 'YYYY-MM-DD HH:MM:SS')

    Returns:
        dict: dictionary with user details. Key fields include:
            - Basic info: gender, location, user_type
            - Behavioral features: disposition_effect, lottery_preference, etc.
            - Financials: current_cash, total_value, return_rate, etc.
            - Holdings: cur_positions, stock_returns, etc.
            - Preferences: fol_ind, strategy, etc.
        Returns an empty dict if the user does not exist.

    Notes:
        - Automatically parses JSON-format fields
        - Handles text encoding robustly
        - Provides error handling for malformed fields
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Query the user's basic information and investment data, including `created_at`
    query = """
        SELECT gender, location, user_type,
               bh_disposition_effect_category, bh_lottery_preference_category,
               bh_total_return_category, bh_annual_turnover_category,
               bh_underdiversification_category, trade_count_category,
               sys_prompt, prompt, self_description,
               trad_pro, fol_ind, ini_cash, initial_positions,
               current_cash, cur_positions, total_value,
               total_return, return_rate, stock_returns, yest_returns,
               created_at
        FROM Profiles
        WHERE user_id = ? AND created_at = ?"""
    cursor.execute(query, (user_id, created_at))

    result = cursor.fetchone()

    # If no user is found, return an empty dict
    if result is None:
        conn.close()
        return {}

    # Map query result to dictionary
    user_profile = {
        "gender": result[0],
        "location": result[1],
        "user_type": result[2],
        "bh_disposition_effect_category": result[3],
        "bh_lottery_preference_category": result[4],
        "bh_total_return_category": result[5],
        "bh_annual_turnover_category": result[6],
        "bh_underdiversification_category": result[7],
        "trade_count_category": result[8],
        "sys_prompt": result[9],
        "prompt": result[10],
        "self_description": result[11],
        "trad_pro": result[12],
        "fol_ind": json.loads(result[13]) if result[13] else [],  # process `fol_ind` field
        "ini_cash": result[14],
        "initial_positions": (
            json.loads(result[15]) if result[15] else None
        ),  # process `initial_positions` field
        "current_cash": result[16],
        "cur_positions": (
            json.loads(result[17]) if result[17] else None
        ),  # process `cur_positions` field
        "total_value": result[18],
        "total_return": result[19],
        "return_rate": result[20],
        "stock_returns": (
            json.loads(result[21]) if result[21] else None
        ),  # process `stock_returns` field
        "yest_returns": (
            json.loads(result[22]) if result[22] else None
        ),  # process `yest_returns` field
        "created_at": result[23],  # added `created_at` field
        "user_id": user_id,
    }

    # Handle `fol_ind` field: ensure parsing to a list
    fol_ind = result[13]
    if fol_ind:
        try:
            # Parse JSON and ensure proper decoding
            user_profile["fol_ind"] = json.loads(fol_ind)
        except json.JSONDecodeError:
            # If parsing fails, try to coerce into a list
            if (
                isinstance(fol_ind, str)
                and fol_ind.startswith("[")
                and fol_ind.endswith("]")
            ):
                user_profile["fol_ind"] = [
                    item.strip().strip('"') for item in fol_ind[1:-1].split(",")
                ]
            else:
                user_profile["fol_ind"] = [fol_ind]
            print(
                f"Warning: fol_ind field is not valid JSON; attempted conversion to list."
            )
    else:
        user_profile["fol_ind"] = []

    # Process fields that may contain JSON strings
    json_fields = {
        "initial_positions": result[15],
        "cur_positions": result[17],
        "stock_returns": result[21],
        "yest_returns": result[22],
    }

    for field, value in json_fields.items():
        try:
            # Attempt to parse the string as JSON
            user_profile[field] = json.loads(value) if value else None
        except json.JSONDecodeError:
            # If parsing fails, keep the original value
            user_profile[field] = value
            print(f"Warning: field {field} is not valid JSON; keeping original value.")

    conn.close()
    return user_profile


def get_user_trading_records(
    user_id: str, start_date: str = None, end_date: str = None, db_path=DB_PATH
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get user's trading records and daily trade counts."""
    conn = sqlite3.connect(db_path)
    try:
        if start_date is None and end_date is None:
            query = """
            SELECT date_time, stock_id, stock_name, price, trading_direction, volume, industry
            FROM TradingDetails 
            WHERE user_id = ? 
            ORDER BY date_time
            """
            df = pd.read_sql_query(query, conn, params=(user_id,))
        else:
            try:
                start_dt = (
                    datetime.strptime(start_date, "%Y-%m-%d")
                    if start_date
                    else datetime(1970, 1, 1)
                )
                end_dt = (
                    datetime.strptime(end_date, "%Y-%m-%d")
                    if end_date
                    else datetime.now()
                )
            except ValueError:
                raise ValueError("Dates must be in YYYY-MM-DD format")

            query = """
            SELECT date_time, stock_id, stock_name, price, trading_direction, volume, industry
            FROM TradingDetails 
            WHERE user_id = ? 
            AND datetime(date_time) BETWEEN datetime(?) AND datetime(?)
            ORDER BY date_time
            """
            df = pd.read_sql_query(
                query, conn, params=(user_id, start_dt.isoformat(), end_dt.isoformat())
            )

        df["date_time"] = pd.to_datetime(df["date_time"])
        daily_counts = (
            df.groupby(df["date_time"].dt.strftime("%Y%m%d")).size().reset_index()
        )
        daily_counts.columns = ["time", "trades_count"]
        daily_counts = daily_counts.sort_values("time").reset_index(drop=True)

        return df, daily_counts
    finally:
        conn.close()


def get_all_user_ids(
    db_path: str = DB_PATH, timestamp: Optional[pd.Timestamp] = None
) -> list:
    """
    Retrieve all user IDs from the database.

    Args:
        db_path (str): path to the database file (defaults to DB_PATH)
        timestamp (Optional[pd.Timestamp]): optional cutoff timestamp to filter users

    Returns:
        list: list of user_id strings
    """
    try:
        # Connect to the database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Build the SQL query
        if timestamp is not None:
            # If a timestamp is provided, filter records created on or before it
            query = "SELECT DISTINCT user_id FROM Profiles WHERE created_at <= ?"
            cursor.execute(query, (timestamp.strftime("%Y-%m-%d %H:%M:%S"),))
        else:
            # If no timestamp is provided, return all users
            query = "SELECT DISTINCT user_id FROM Profiles"
            cursor.execute(query)

        # Extract user_id values and return as a list
        results = cursor.fetchall()
        user_ids = [row[0] for row in results]
        conn.close()
        return user_ids

    except Exception as e:
        print(f"Error fetching user IDs: {e}")
        return []


def save_graph(
    G: nx.Graph, filename: str, output_dir: str = "data/", format: str = "pickle"
) -> bool:
    """
    Save a NetworkX graph to disk.

    Supports GraphML (human-readable, cross-platform) and Pickle
    (compact, fast loading but Python-specific) formats. Use 'both' to
    save in both formats.

    Args:
        G (nx.Graph): NetworkX graph to save
        filename (str): base filename (without extension)
        output_dir (str): directory to save files (default 'data/')
        format (str): 'graphml', 'pickle', or 'both'

    Returns:
        bool: True on success, False on failure
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        if format in ["graphml", "both"]:
            graphml_path = os.path.join(output_dir, f"{filename}.graphml")
            nx.write_graphml(G, graphml_path)

        if format in ["pickle", "both"]:
            pickle_path = os.path.join(output_dir, f"{filename}.pkl")
            with open(pickle_path, "wb") as f:
                pickle.dump(G, f)

        return True

    except Exception as e:
        print(f"Error saving graph: {e}")
        return False


def load_graph(
    filename: str, input_dir: str = "data/", format: str = "pickle"
) -> Optional[nx.Graph]:
    """
    Load a NetworkX graph from disk.

    Args:
        filename (str): base filename without extension
        input_dir (str): directory containing graph files
        format (str): 'graphml' or 'pickle'

    Returns:
        Optional[nx.Graph]: the loaded graph, or None on failure
    """
    try:
        if format == "graphml":
            path = os.path.join(input_dir, f"{filename}.graphml")
            return nx.read_graphml(path)
        else:
            path = os.path.join(input_dir, f"{filename}.pkl")
            with open(path, "rb") as f:
                return pickle.load(f)

    except Exception as e:
        print(f"Error loading graph: {e}")
        return None


def build_graph(
    db_path: str = DB_PATH,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
    similarity_threshold: float = 0.1,  # similarity threshold
    save: bool = True,  # whether to save the graph
    save_name: str = "user_graph",  # output filename
    output_dir: str = "data/graph",  # output directory
) -> nx.Graph:
    """
    Build a user similarity graph based on trading behavior.

    Args:
        db_path: database path
        start_date: start date for trades
        end_date: end date for trades
        similarity_threshold: similarity threshold; only edges above this
            value are added
        save: whether to persist the graph to disk
        save_name: filename to use when saving
        output_dir: directory to save graphs

    Returns:
        NetworkX graph with user similarity edges and node attributes

    Raises:
        ValueError: if trade records cannot be retrieved or data is invalid
    """
    try:
        # Get all user IDs
        conn = sqlite3.connect(db_path)
        user_ids = pd.read_sql_query("SELECT DISTINCT user_id FROM Profiles", conn)[
            "user_id"
        ].tolist()
        conn.close()

        # Retrieve trading records for all users
        trading_records_df_list = []
        for user_id in user_ids:
            user_trading_records_df, _ = get_user_trading_records(
                user_id=user_id,
                db_path=db_path,
                start_date=start_date,
                end_date=end_date,
            )
            if user_trading_records_df is not None:
                user_trading_records_df["user_id"] = user_id
                trading_records_df_list.append(user_trading_records_df)

        # Concatenate all users' trading records
        trading_records_df = pd.concat(trading_records_df_list, ignore_index=True)

        # Build each user's stock portfolio (set of stock_ids)
        user_portfolios = {}
        for user_id in user_ids:
            user_trading_records = trading_records_df[
                trading_records_df["user_id"] == user_id
            ]
            if not user_trading_records.empty:
                user_portfolios[user_id] = set(user_trading_records["stock_id"])
            else:
                user_portfolios[user_id] = set()  # If a user has no trades, assign an empty set

        # Compute similarity scores between users
        edge_scores = []
        for user1, stocks1 in user_portfolios.items():
            for user2, stocks2 in user_portfolios.items():
                if user1 >= user2:
                    continue

                # Compute Jaccard similarity
                intersection = len(stocks1 & stocks2)
                union = len(stocks1 | stocks2)
                if union == 0:
                    continue

                similarity = intersection / union
                if similarity > similarity_threshold:  # 只保留超过阈值的相似性
                    edge_scores.append((user1, user2, similarity))

        # Build the graph
        G = nx.Graph()
        G.add_nodes_from(user_ids)  # Add all users as nodes

        # Add edges
        for user1, user2, score in edge_scores:
            G.add_edge(user1, user2, weight=score)

        # Add industry and category attributes to each node
        for user_id in G.nodes():
            industry, category_ch, category_eng = get_top_industry_and_category(
                user_id=user_id, db_path=db_path
            )
            if industry is None or category_ch is None or category_eng is None:
                # Preserve runtime literal values; add English annotation in comments
                industry = industry if industry else "未知"  # English: "Unknown"
                category_ch = category_ch if category_ch else "未知"  # English: "Unknown"
                category_eng = category_eng if category_eng else "Unknown"
            G.nodes[user_id]["industry"] = industry
            G.nodes[user_id]["category_ch"] = category_ch
            G.nodes[user_id]["category_eng"] = category_eng

        # Save graph
        if save:
            save_graph(G=G, filename=save_name, output_dir=output_dir, format="pickle")

        return G

    except Exception as e:
        raise ValueError(f"Failed to build user similarity graph: {str(e)}")


def get_top_n_users_by_degree(G: nx.Graph, top_n: int) -> list:
    """
    Returns the top_n user IDs by degree in the graph.

    Args:
        G: NetworkX graph
        top_n: number of top-degree users to return

    Returns:
        list: user IDs of the top_n users by degree
    """
    # Get degrees for all nodes
    degrees = dict(G.degree())

    # Sort by degree descending and extract user_id
    sorted_users = sorted(
        G.nodes(data=True),  # 获取节点及其属性
        key=lambda x: degrees[x[0]],  # 按度数排序
        reverse=True,  # 降序排列
    )

    # 提取前 top_n 个用户的 user_id
    top_n_users = [user[0] for user in sorted_users[:top_n]]

    return top_n_users


def build_graph_new(
    db_path: str = DB_PATH,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
    similarity_threshold: float = 0.1,  # 相似性阈值
    time_decay_factor: float = 0.1,  # 时间衰减因子
    save: bool = True,  # 是否保存图
    save_name: str = "user_graph",  # 保存的文件名
    output_dir: str = "data/graph",  # 保存的目录
) -> nx.Graph:
    """
    构建基于行业相似性和时间衰减的用户关系网络图

    该函数是用户关系网络构建的核心算法，基于用户的投资行业偏好
    和时间衰减因子构建复杂的社交网络图。相比传统的股票相似性，
    行业相似性更能反映用户的投资理念和策略倾向。

    核心算法特性：
    1. 行业相似性：基于用户投资的行业分布计算相似性
    2. 时间衰减：近期交易的权重更高，体现投资偏好的变化
    3. 加权Jaccard相似性：考虑交易频次和时间权重的相似性计算
    4. 孤立节点处理：确保所有用户都在网络中有连接
    5. 节点属性丰富：包含行业偏好、分类等详细信息

    算法流程：
    1. 获取所有用户的交易记录
    2. 按行业分组并应用时间衰减权重
    3. 计算用户间的加权行业相似性
    4. 构建网络图并添加边
    5. 处理孤立节点
    6. 添加节点属性信息

    Args:
        db_path (str): 用户数据库文件路径
        start_date (str): 交易记录分析的开始日期
        end_date (str): 交易记录分析的结束日期
        similarity_threshold (float): 相似性阈值，低于此值的连接将被忽略
        time_decay_factor (float): 时间衰减因子，控制历史交易的权重衰减速度
        save (bool): 是否保存构建的图到文件
        save_name (str): 保存的文件名（不含扩展名）
        output_dir (str): 图文件保存目录

    Returns:
        nx.Graph: 构建完成的用户关系网络图，包含：
            - 节点：所有用户ID
            - 边：用户间的相似性连接（权重为相似性得分）
            - 节点属性：industry, category_ch, category_eng

    Raises:
        ValueError: 当无法获取交易记录或数据处理失败时抛出

    Note:
        - 使用指数衰减函数计算时间权重
        - 相似性基于加权Jaccard系数
        - 自动处理孤立节点以确保网络连通性
        - 支持大规模用户网络的高效构建
    """
    try:
        # 获取所有用户ID
        conn = sqlite3.connect(db_path)
        user_ids = pd.read_sql_query("SELECT DISTINCT user_id FROM Profiles", conn)[
            "user_id"
        ].tolist()
        conn.close()

        # 获取所有用户的交易记录
        trading_records_df_list = []
        for user_id in user_ids:
            user_trading_records_df, _ = get_user_trading_records(
                user_id=user_id,
                db_path=db_path,
                start_date=start_date,
                end_date=end_date,
            )
            if user_trading_records_df is not None:
                user_trading_records_df["user_id"] = user_id
                trading_records_df_list.append(user_trading_records_df)

        # 合并所有用户的交易记录
        trading_records_df = pd.concat(trading_records_df_list, ignore_index=True)

        # 将日期列转换为 datetime 类型
        trading_records_df["date_time"] = pd.to_datetime(
            trading_records_df["date_time"]
        )

        # 获取每个用户购买的行业及其时间权重
        user_industries = defaultdict(
            lambda: defaultdict(float)
        )  # {user_id: {industry: weighted_count}}
        current_time = datetime.now()  # 当前时间，用于计算时间衰减

        for _, row in trading_records_df.iterrows():
            user_id = row["user_id"]
            industry = row["industry"]
            trade_time = row["date_time"]

            if industry:  # 确保行业信息不为空
                # 计算时间衰减权重
                time_diff = (current_time - trade_time).days  # 时间差（天数）
                time_weight = np.exp(-time_decay_factor * time_diff)  # 指数衰减

                # 更新用户行业的加权计数
                user_industries[user_id][industry] += time_weight

        # 计算用户之间的行业相似性得分（考虑时间衰减）
        edge_scores = []
        for user1, industries1 in user_industries.items():
            for user2, industries2 in user_industries.items():
                if user1 >= user2:
                    continue

                # 计算加权 Jaccard 相似性
                intersection = set(industries1.keys()) & set(industries2.keys())
                union = set(industries1.keys()) | set(industries2.keys())

                if not union:
                    continue

                # 计算加权交集和并集
                weighted_intersection = sum(
                    min(industries1[industry], industries2[industry])
                    for industry in intersection
                )
                weighted_union = sum(
                    max(industries1.get(industry, 0), industries2.get(industry, 0))
                    for industry in union
                )

                similarity = (
                    weighted_intersection / weighted_union if weighted_union > 0 else 0
                )

                if similarity > similarity_threshold:  # 只保留超过阈值的相似性
                    edge_scores.append((user1, user2, similarity))

        # 构建图
        G = nx.Graph()
        G.add_nodes_from(user_ids)  # 将所有用户添加为节点

        # 添加边
        for user1, user2, score in edge_scores:
            G.add_edge(user1, user2, weight=score)

        # 检查是否有孤立节点，如果有则为其添加边，权重为最小值
        isolated_nodes = list(nx.isolates(G))  # 获取所有孤立节点
        if isolated_nodes:
            min_weight = (
                min(score for _, _, score in edge_scores)
                if edge_scores
                else similarity_threshold
            )
            for i in range(len(isolated_nodes) - 1):
                G.add_edge(isolated_nodes[i], isolated_nodes[i + 1], weight=min_weight)

        # 为每个节点添加行业和类别属性
        for user_id in G.nodes():
            industry, category_ch, category_eng = get_top_industry_and_category(
                user_id=user_id, db_path=db_path
            )
            if industry is None or category_ch is None or category_eng is None:
                industry = industry if industry else "未知"
                category_ch = category_ch if category_ch else "未知"
                category_eng = category_eng if category_eng else "Unknown"
            G.nodes[user_id]["industry"] = industry
            G.nodes[user_id]["category_ch"] = category_ch
            G.nodes[user_id]["category_eng"] = category_eng

        # 保存图
        if save:
            save_graph(G=G, filename=save_name, output_dir=output_dir, format="pickle")

        return G

    except Exception as e:
        raise ValueError(f"Failed to build user similarity graph: {str(e)}")


def update_graph(
    G: nx.Graph,
    start_date: str = "2023-01-01",
    end_date: str = "2023-12-31",
    db_path: str = DB_PATH,
    sparsity_factor: float = 0.15,
) -> nx.Graph:
    """
    基于新的日期范围更新图中的节点和边，允许新的边被添加。

    参数:
        G: 现有的 NetworkX 图。
        start_date: 新的开始日期（格式为 'YYYY-MM-DD'）。
        end_date: 新的结束日期（格式为 'YYYY-MM-DD'）。
        db_path: 数据库路径。
        sparsity_factor: 新增边的稀疏因子（0-1），控制新增边的比例。

    返回:
        更新后的 NetworkX 图。

    异常:
        ValueError: 如果无法获取交易记录或数据无效。
    """
    try:
        # 获取现有图中的所有用户ID
        existing_user_ids = set(G.nodes())

        # 获取所有用户ID（包括新用户）
        conn = sqlite3.connect(db_path)
        all_user_ids = pd.read_sql_query("SELECT DISTINCT user_id FROM Profiles", conn)[
            "user_id"
        ].tolist()
        conn.close()

        # 获取所有用户的交易记录
        trading_records_df_list = []
        for user_id in all_user_ids:
            user_trading_records_df, _ = get_user_trading_records(
                user_id=user_id,
                db_path=db_path,
                start_date=start_date,
                end_date=end_date,
            )
            if user_trading_records_df is not None:
                user_trading_records_df["user_id"] = user_id
                trading_records_df_list.append(user_trading_records_df)

        # 合并所有用户的交易记录
        trading_records_df = pd.concat(trading_records_df_list, ignore_index=True)

        # 获取每个用户的股票组合
        user_portfolios = (
            trading_records_df.groupby("user_id")["stock_id"].apply(set).to_dict()
        )

        # 更新现有图的边权重
        for user1, user2 in G.edges():
            if user1 in user_portfolios and user2 in user_portfolios:
                stocks1 = user_portfolios[user1]
                stocks2 = user_portfolios[user2]

                # 计算 Jaccard 相似性
                intersection = len(stocks1 & stocks2)
                union = len(stocks1 | stocks2)
                if union == 0:
                    similarity = 0
                else:
                    similarity = intersection / union

                # 更新边权重
                G[user1][user2]["weight"] = similarity

        # 添加新用户（如果有）
        new_user_ids = set(all_user_ids) - existing_user_ids
        for new_user_id in new_user_ids:
            if new_user_id in user_portfolios:
                stocks_new = user_portfolios[new_user_id]

                # 计算新用户与现有用户的相似性
                for existing_user_id in existing_user_ids:
                    if existing_user_id in user_portfolios:
                        stocks_existing = user_portfolios[existing_user_id]

                        # 计算 Jaccard 相似性
                        intersection = len(stocks_new & stocks_existing)
                        union = len(stocks_new | stocks_existing)
                        if union == 0:
                            similarity = 0
                        else:
                            similarity = intersection / union

                        # 添加新边
                        if similarity > 0:
                            G.add_edge(new_user_id, existing_user_id, weight=similarity)

        # 计算新增边的候选列表
        new_edge_candidates = []
        for user1 in existing_user_ids:
            for user2 in existing_user_ids:
                if user1 >= user2:
                    continue

                if user1 in user_portfolios and user2 in user_portfolios:
                    stocks1 = user_portfolios[user1]
                    stocks2 = user_portfolios[user2]

                    # 计算 Jaccard 相似性
                    intersection = len(stocks1 & stocks2)
                    union = len(stocks1 | stocks2)
                    if union == 0:
                        similarity = 0
                    else:
                        similarity = intersection / union

                    # 如果边不存在且相似性大于 0，则添加到候选列表
                    if not G.has_edge(user1, user2) and similarity > 0:
                        new_edge_candidates.append((user1, user2, similarity))

        # 按相似性得分排序
        new_edge_candidates.sort(key=lambda x: x[2], reverse=True)

        # 根据稀疏因子保留新增边
        num_new_edges_to_keep = int(len(new_edge_candidates) * sparsity_factor)
        for i in range(len(new_edge_candidates)):
            if i >= num_new_edges_to_keep:
                break
            user1, user2, similarity = new_edge_candidates[i]
            G.add_edge(user1, user2, weight=similarity)

        # 为每个节点更新行业和类别属性
        for user_id in G.nodes():
            industry, category_ch, category_eng = get_top_industry_and_category(
                user_id=user_id, db_path=db_path
            )
            if industry is None or category_ch is None or category_eng is None:
                industry = industry if industry else "未知"
                category_ch = category_ch if category_ch else "未知"
                category_eng = category_eng if category_eng else "Unknown"
            G.nodes[user_id]["industry"] = industry
            G.nodes[user_id]["category_ch"] = category_ch
            G.nodes[user_id]["category_eng"] = category_eng

        return G

    except Exception as e:
        raise ValueError(f"Failed to update graph: {str(e)}")


def visualize_graph(G, radius=5, width=0.1):
    # Industry-specific color mapping
    industry_colors = {
        "Manufacturing": "#FF6B6B",
        "Energy and Resources": "#4ECDC4",
        "Financial Services": "#45B7D1",
        "Infrastructure and Engineering": "#96CEB4",
        "Consumer Goods": "#FFEEAD",
        "Technology and Communication": "#FFB347",
        "Transportation and Logistics": "#A47786",
        "Real Estate": "#87CEEB",
        "Tourism and Services": "#98FB98",
        "Chemical and Pharmaceuticals": "#DDA0DD",
    }

    # Get node colors
    node_colors = [
        industry_colors.get(G.nodes[node].get("category_eng", "other"), "#D3D3D3")
        for node in G.nodes()
    ]

    # Group nodes by industry
    industry_groups = {}
    for node in G.nodes():
        industry = G.nodes[node].get("category_eng", "other")
        if industry not in industry_groups:
            industry_groups[industry] = []
        industry_groups[industry].append(node)

    # Create a custom layout to group nodes by industry
    pos = {}
    num_industries = len(industry_groups)
    angle_step = (
        2 * np.pi / num_industries
    )  # Divide the circle into equal parts for each industry
    radius = radius  # Radius of the main circle

    for i, (industry, nodes) in enumerate(industry_groups.items()):
        # Calculate the center of the sub-circle for this industry
        center_x = radius * np.cos(i * angle_step)
        center_y = radius * np.sin(i * angle_step)

        # Create a subgraph for each industry
        subgraph = G.subgraph(nodes)
        # Use a circular layout for each industry group
        subgraph_pos = nx.circular_layout(
            subgraph, scale=0.3, center=(center_x, center_y)
        )
        pos.update(subgraph_pos)

    # Create visualization
    plt.figure(figsize=(15, 15))

    # Draw network
    nx.draw(
        G,
        pos,
        node_size=50,
        node_color=node_colors,
        with_labels=False,
        width=0.1,
        alpha=0.8,
    )

    # Add legend
    legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=industry,
            markerfacecolor=color,
            markersize=10,
        )
        for industry, color in industry_colors.items()
    ]
    plt.legend(
        handles=legend_elements,
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        title="Industries",
    )

    plt.title("Industry Network Graph (Grouped by Industry)")
    plt.tight_layout()
    plt.show()
