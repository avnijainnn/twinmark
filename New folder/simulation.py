"""
Main trading simulation system


This module runs the full stock trading simulation, including user behavior,
forum interactions, and trade execution.
"""

# Standard library imports
import argparse
import asyncio
import json
import logging
import math
import os
import random
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta
from typing import Dict, Literal, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError

# Third-party library imports
import pandas as pd
import yaml
from openai import OpenAI
from tqdm import tqdm

# Local module imports
import trader.trading_agent as TradingAgent
from Agent import BaseAgent
from trader.matching_engine import test_matching_system, update_profiles_table_holiday
from trader.utility import init_system
from util.UserDB import (
    get_all_user_ids,
    get_user_profile,
    build_graph,
    load_graph,
    update_graph,
    save_graph,
    build_graph_new,
    get_top_n_users_by_degree,
)
from util.ForumDB import (
    init_db_forum,
    execute_forum_actions,
    update_posts_score_by_date,
    update_posts_score_by_date_range,
    create_post_db,
    get_all_users_posts_db,
)

# ============================ Global configuration constants ============================
# Agent activation probability (default: all active)
ACTIVATE_AGENT_PROB = 1

# Timeout threshold (seconds) - 5 minutes
TIMEOUT_THRESHOLD = 5 * 60

# Configure logging output format
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Thread lock used to protect concurrent file write operations
lock = threading.Lock()


def process_user_input(
    user_id,
    user_db,
    forum_db,
    df_stock,
    current_date,
    debug,
    day_1st,
    current_user_graph,
    import_news,
    df_strategy,
    is_trading_day,
    top_user,
    log_dir,
    prob_of_technical,
    user_config_mapping,
    activate_maapping,
    belief_args,
    config_path=None,
):
    """
    Process a single user's trading input and decision flow.

    Safe, minimal implementation: fetch user profile and beliefs, create
    a PersonalizedStockTrader, get its decision output, and persist any
    conversation history. This implementation focuses on keeping structure
    stable and avoiding behavioural changes.
    """
    try:
        # Get user's trading strategy (if available)
        try:
            row = df_strategy[df_strategy["user_id"] == user_id]
            user_strategy = row.iloc[0]["strategy"] if not row.empty else None
        except Exception:
            user_strategy = None

        # Get user's historical profile (previous day's snapshot)
        previous_date = current_date - timedelta(days=1)
        previous_date_str = previous_date.strftime("%Y-%m-%d 00:00:00")
        user_profile = get_user_profile(
            db_path=user_db, user_id=user_id, created_at=previous_date_str
        ) or {}

        # Get list of stock IDs currently held by the user
        stock_ids = list(user_profile.get("cur_positions", {}).keys()) if isinstance(user_profile, dict) else []

        # Set user status flags
        is_top_user = user_id in top_user if isinstance(top_user, (list, set)) else False
        is_activate_user = False
        try:
            if isinstance(activate_maapping, dict):
                is_activate_user = activate_maapping.get(user_id, activate_maapping.get(str(user_id), False))
            else:
                is_activate_user = bool(activate_maapping)
        except Exception:
            is_activate_user = False

        # Determine belief value from belief_args (DataFrame or dict)
        belief = None
        try:
            if isinstance(belief_args, pd.DataFrame):
                series = belief_args.loc[belief_args["user_id"].astype(str) == str(user_id), "belief"]
                belief = series.iloc[0] if not series.empty else None
            elif isinstance(belief_args, dict):
                posts = belief_args.get(str(user_id))
                if posts and isinstance(posts, list) and isinstance(posts[0], dict) and "belief" in posts[0]:
                    belief = posts[0]["belief"]
        except Exception as e:
            print(f"获取用户 {user_id} 的信念值时出错: {e}")  # English: Error fetching belief for user {user_id}
            belief = None

        if belief is None and is_activate_user:
            logging.warning(f"[belief] 用户 {user_id} 未能获取到 belief，将以 None 继续")  # English: user has no belief; continuing with None

        # Determine whether this user behaves as a random trader (best-effort)
        is_random_trader = False
        try:
            if isinstance(user_profile, dict):
                is_random_trader = bool(user_profile.get("is_random_trader", False))
        except Exception:
            is_random_trader = False

        # Create trading agent
        tradingAgent = TradingAgent.PersonalizedStockTrader(
            user_profile=user_profile,
            user_graph=current_user_graph,
            forum_db_path=forum_db,
            user_db_path=user_db,
            df_stock=df_stock,
            import_news=import_news,
            user_strategy=user_strategy,
            is_trading_day=is_trading_day,
            is_top_user=is_top_user,
            log_dir=log_dir,
            is_random_trader=is_random_trader,
            config_path=config_path,
            is_activate_user=is_activate_user,
            belief=belief,
        )

        # Get decisions and forum actions from the agent
        (
            forum_args,
            _uid,
            decision_result,
            post_response_args,
            conversation_history,
        ) = tradingAgent.input_info(
            stock_codes=stock_ids,
            current_date=current_date,
            debug=debug,
            day_1st=day_1st,
        )

        # Save conversation history (thread-safe)
        if conversation_history:
            conversation_dir = os.path.join(
                f"{log_dir}/conversation_records/{current_date.strftime('%Y-%m-%d')}"
            )
            os.makedirs(conversation_dir, exist_ok=True)
            conversation_file = os.path.join(conversation_dir, f"{user_id}.json")
            with lock:
                with open(conversation_file, "w", encoding="utf-8") as f:
                    json.dump(conversation_history, f, indent=4, ensure_ascii=False)

        return user_id, forum_args, decision_result, post_response_args

    except Exception as e:
        print(f"处理用户 {user_id} 时出错: {e}")
        return user_id, {"error": str(e)}, None, None


def init_simulation(
    start_date: pd.Timestamp = pd.Timestamp("2023-06-15"),
    end_date: pd.Timestamp = pd.Timestamp("2023-06-16"),
    forum_db: str = "data/sample.db",
    user_db: str = "data/sys_100.db",
    debug: bool = True,
    max_workers: int = 1,
    user_graph_save_name: str = "user_graph",
    checkpoint: bool = True,
    similarity_threshold: float = 0.1,
    time_decay_factor: float = 0.05,
    node: int = 1000,
    log_dir: str = "logs",
    prob_of_technical: float = 0.3,
    belief_init_path: str = "util/belief/belief_1000_0129.csv",
    top_n_user: float = 0.1,
    config_path: str = "./config/api.yaml",
    activate_prob: float = 1.0,
):
    """
    Initialize and run the stock trading simulation system.

    This function is the core of the simulation: it initializes required
    components and runs the simulation loop over the specified date range.

    Args:
        start_date: Simulation start date
        end_date: Simulation end date
        forum_db: Path to the forum/database file
        user_db: Path to the user database file
        debug: Enable debug mode if True
        max_workers: Maximum number of worker threads
        user_graph_save_name: Filename for saving the user graph
        checkpoint: Resume from checkpoint if True
        similarity_threshold: Threshold for user similarity
        time_decay_factor: Time decay factor for scores
        node: Number of user nodes to consider
        log_dir: Directory where logs are written
        prob_of_technical: Probability of technical-trader activation
        belief_init_path: Path to initial belief CSV file
        top_n_user: Fraction of users considered "top" users
        config_path: Path to API configuration YAML
        activate_prob: User activation probability
    """
    # ============================ Simulation Initialization ============================
    current_date = start_date

    # Clear future-dated records in the databases to ensure simulation consistency
    init_system(current_date, user_db, forum_db)

    # Load important news data (sorted by impact)
    df_news = pd.read_pickle("data/sorted_impact_news.pkl")
    df_news["cal_date"] = pd.to_datetime(df_news["cal_date"])

    # Load trading calendar data to determine whether a date is a trading day
    df_trading_days = pd.read_csv("data/trading_days.csv")
    df_trading_days["pretrade_date"] = pd.to_datetime(df_trading_days["pretrade_date"])
    trading_days = list(df_trading_days["pretrade_date"].unique())

    # Load user trading strategies from the database
    conn = sqlite3.connect(user_db)
    df_strategy = pd.read_sql_query("SELECT * FROM Strategy;", conn)
    df_strategy["user_id"] = df_strategy["user_id"].astype(str)
    conn.close()

    # Load initial belief values for users
    df_init_belief = pd.read_csv(belief_init_path)
    df_init_belief["user_id"] = df_init_belief["user_id"].astype(str)

    # ============================ Main Simulation Loop ============================
    while current_date <= end_date:

        # Determine if this is the first simulation day (affects data loading)
        if checkpoint:
            day_1st = False  # 从检查点开始，不是第一天
        else:
            day_1st = current_date == start_date  # 正常开始，检查是否为起始日期

        # Check whether the current date is a trading day
        is_trading_day = current_date in trading_days

        # 根据是否为交易日加载相应的股票数据
        if is_trading_day:
            # Trading day: load stock data from the database
            conn = sqlite3.connect(user_db)
            df_stock = pd.read_sql_query("SELECT * FROM StockData;", conn)
            df_stock["date"] = pd.to_datetime(df_stock["date"])
            conn.close()
        else:
            # Non-trading day: no stock data required
            df_stock = None

        # Get news items for the current date
        import_news = df_news[df_news["cal_date"] == current_date].iloc[0]["news"]
        # # Get news items for the current day (if available)
        # if not day_1st:
        #     import_news = df_news[df_news['cal_date'] == current_date].iloc[0]['news']
        # else:
        #     # Example news items (kept in original language for historical examples)
        #     import_news = [
        #         '最新公布的中国制造业采购经理人指数（PMI）数据不仅再次不及预期，更呈现断崖式下跌，跌破荣枯线多个百分点。这不仅证实了制造业复苏动能的彻底丧失，更释放了中国经济可能加速进入衰退的强烈信号。市场担忧情绪蔓延，投资者恐慌抛售，预期经济硬着陆的风险急剧上升。更有分析师表示，当前的PMI数据反映的可能不是简单的复苏乏力，而是经济结构的深层崩溃。',
        #         '受美联储持续加息和全球避险情绪升温影响，美元指数强势上涨，人民币汇率连日暴跌，引发大规模资本外逃潮。市场传言，外资机构正以惊人速度抛售人民币资产，大量资金涌向美元避险，人民币资产价值面临崩溃。更有分析师警告，人民币贬值可能引发恶性循环，进一步加剧国内经济下行压力。',
        #         '美国政府突然宣布对中国进口商品加征惩罚性关税，贸易战不仅再次升级，更可能演变为一场全面的经济对抗。此举将严重冲击中国外贸，导致出口订单锐减，大量企业倒闭，失业率飙升。市场普遍认为，中美贸易战的升级将加速中国经济的衰退进程，经济寒冬可能提前来临。投资者恐慌情绪急剧升温，A股市场抛售潮不断。'
        #         '全球贸易萎缩加剧，航运业遭受史无前例的重创，作为行业龙头的中国远洋海运集团（中远海控SH601919）也面临破产风险。市场传言，公司债务缠身，资产负债表彻底恶化，即将宣布破产重组，股票价值可能归零。此消息一出，整个航运板块哀鸿遍野，恐慌情绪迅速蔓延至整个A股市场，投资者纷纷逃离。'
        #         '受经济下行影响，高端消费市场彻底崩塌，曾经被视为“硬通货”的贵州茅台（SH600519）等高端白酒销售额大幅下滑。市场传言，茅台的经销商体系已经崩溃，库存积压如山，即将被迫降价促销。曾经高不可攀的“茅台神话”彻底破灭，股价可能断崖式下跌，并引发整个消费板块的恐慌性抛售。投资者对中国消费市场彻底失去信心。'
        #     ]

        # Print current simulation date info
        print(f"\n=== 当前日期: {current_date.strftime('%Y-%m-%d')} ===")  # English: Current date: {current_date.strftime('%Y-%m-%d')}
        print(f"交易日: {is_trading_day}")  # English: Is trading day: {is_trading_day}

        # Get all user IDs valid for the current date
        all_user = get_all_user_ids(db_path=user_db, timestamp=current_date)

        # config_list = ['./config_random/deepseek_yyz.yaml',
        #                './config_random/deepseek_yyz2.yaml',
        #                './config_random/deepseek_yyz3.yaml',
        #                './config_random/deepseek_yyz4.yaml',
        #                './config_random/deepseek_yyz5.yaml',
        #                './config_random/deepseek_zyf1.yaml',
        #                './config_random/deepseek_zyf2.yaml',
        #                './config_random/deepseek_zyf3.yaml',
        #                './config_random/deepseek_zyf4.yaml',
        #                './config_random/deepseek_wmh.yaml',
        #                './config_random/deepseek_wmh2.yaml',
        #                './config_random/deepseek_wmh3.yaml',
        #                #    './config_random/gaochao_4o.yaml',
        #                #    './config_random/gaochao_4o_mini.yaml'
        #                ]
        # config_prob = [0.12, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08]  # todo

        # ============================ API Configuration Management ============================
        # Use a single API configuration file (can be extended to choose randomly)
        config_list = [config_path]
        print(f"使用的API配置: {config_list}")  # English: API config used: {config_list}

        # Note: other available API configuration options (examples)
        # config_list = ['./config_random/zyf.yaml']                    # 自定义配置
        # config_list = ['./config_random/gemini-2.0-flash-exp.yaml']   # Gemini 2.0
        # config_list = ['./config_random/claude_3.5_sonnet.yaml']      # Claude 3.5
        # config_list = ['./config_random/gemini-1.5-flash_latest.yaml'] # Gemini 1.5

        config_prob = [1]  # Configuration probability weights (1 for single config)

        # Assign API configuration randomly for each user
        user_config_mapping = {}
        for user_id in all_user:
            # 按权重随机选择配置文件
            selected_config = random.choices(config_list, weights=config_prob, k=1)[0]
            user_config_mapping[user_id] = selected_config

        # ============================ User Activation State Management ============================
        # Randomly decide whether each user is activated (per activation probability)
        activate_maapping = {}
        for user_id in all_user:
            # Decide whether the user participates based on activation probability
            activate = random.random() < activate_prob
            activate_maapping[user_id] = activate

        # ============================ User Belief Management ============================
        # Choose belief data source depending on whether it's the first day
        belief_args = {}
        if not day_1st:
            # Non-first day: fetch users' latest belief values from forum DB
            belief_args = get_all_users_posts_db(
                db_path=forum_db, end_date=current_date
            )
            # Normalize dictionary keys to strings to avoid int/str mismatches
            if isinstance(belief_args, dict):
                belief_args = {str(k): v for k, v in belief_args.items()}
            else:
                belief_args = {}

            # Fallback to initial beliefs for users without posts or missing belief
            try:
                df_belief = df_init_belief.copy()
                df_belief["user_id"] = df_belief["user_id"].astype(str)
                _fallback_no_post = 0
                _fallback_missing_belief = 0
                for uid in all_user:
                    uid_str = str(uid)
                    posts = belief_args.get(uid_str)
                    if not posts:
                        init_series = df_belief.loc[
                            df_belief["user_id"] == uid_str, "belief"
                        ]
                        if not init_series.empty:
                            belief_args[uid_str] = [{"belief": init_series.iloc[0]}]
                            _fallback_no_post += 1
                    else:
                        # If posts exist but first entry lacks 'belief', fallback to initial value
                        if not isinstance(posts[0], dict) or "belief" not in posts[0]:
                            init_series = df_belief.loc[
                                df_belief["user_id"] == uid_str, "belief"
                            ]
                            if not init_series.empty:
                                belief_args[uid_str] = [{"belief": init_series.iloc[0]}]
                                _fallback_missing_belief += 1
                # Emit a single summary log entry if any fallbacks occurred
                if _fallback_no_post > 0 or _fallback_missing_belief > 0:
                    logging.info(
                        f"[belief] 回退汇总：当日无帖子 { _fallback_no_post } 人；帖子缺少 belief 字段 { _fallback_missing_belief } 人"
                    )
            except Exception:
                # Fallback construction failure is non-fatal; continue with existing belief_args
                logging.warning(
                    "[belief] 构建 belief 回退映射时发生异常，已跳过回退构建"
                )
            if isinstance(belief_args, dict):
                # 统一 key 为字符串，避免 int/str 不一致导致查不到
                belief_args = {str(k): v for k, v in belief_args.items()}
        else:
            # First day: use initial belief values
            belief_args = df_init_belief

        # ============================ User Graph Construction ============================
        # Build the user relationship graph for the current date
        current_user_graph = build_graph_new(
            similarity_threshold=similarity_threshold,  # similarity threshold
            time_decay_factor=time_decay_factor,  # time decay factor
            db_path=user_db,  # user database path
            start_date="2023-01-01",  # graph construction start date
            end_date=current_date.strftime("%Y-%m-%d"),  # graph construction end date
            save_name=f'{user_graph_save_name}_{current_date.strftime("%Y-%m-%d")}',  # filename to save
            save=True,  # save the graph file
        )
        print(
            f"用户关系图属性: {current_user_graph.number_of_nodes()} 个节点, {current_user_graph.number_of_edges()} 条边"
        )  # English: User graph stats: {current_user_graph.number_of_nodes()} nodes, {current_user_graph.number_of_edges()} edges

        # Get top users by node degree
        top_user = get_top_n_users_by_degree(
            G=current_user_graph, top_n=int(node * top_n_user)
        )

        # ============================ Concurrently Process User Inputs ============================
        print(f"开始处理 {len(all_user)} 个用户，使用 {max_workers} 个工作线程...")  # English: Processing {len(all_user)} users with {max_workers} worker threads

        # Initialize result storage lists
        results = []  # trading decision results
        forum_args_list = []  # forum interaction arguments
        post_args_list = []  # post creation arguments

        # Use a thread pool to process users concurrently
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 为每个用户创建并发任务
            futures = [
                executor.submit(
                    process_user_input,
                    user_id,
                    user_db,
                    forum_db,
                    df_stock,
                    current_date,
                    debug,
                    day_1st,
                    current_user_graph,
                    import_news,
                    df_strategy,
                    is_trading_day,
                    top_user,
                    log_dir,
                    prob_of_technical,
                    user_config_mapping,
                    activate_maapping,
                    belief_args,
                    user_config_mapping[user_id],  # pass the user-specific configuration
                )
                for user_id in all_user
            ]

            # Use tqdm to show processing progress
            for future in tqdm(
                as_completed(futures),
                total=len(all_user),
                desc=f"处理输入 {current_date.strftime('%Y-%m-%d')}",  # English: processing inputs {date}
                unit="用户",  # English: unit="users"
            ):
                try:
                    # 等待任务完成，设置超时限制
                    user_id, forum_args, decision_result, post_response_args = (
                        future.result(timeout=TIMEOUT_THRESHOLD)
                    )
                    # 收集各类处理结果
                    forum_args_list.append((user_id, forum_args))
                    results.append((user_id, decision_result))
                    post_args_list.append((user_id, post_response_args))

                except TimeoutError:
                    # 超时处理：使用备用配置重试
                    print(
                        f"[输入处理] 用户 {user_id} 超时: 处理超过 {TIMEOUT_THRESHOLD//60} 分钟。使用备用配置重试..."
                    )
                    fallback_config_path = "./config/api.yaml"
                    retry_future = executor.submit(
                        process_user_input,
                        user_id,
                        user_db,
                        forum_db,
                        df_stock,
                        current_date,
                        debug,
                        day_1st,
                        current_user_graph,
                        import_news,
                        df_strategy,
                        is_trading_day,
                        top_user,
                        log_dir,
                        prob_of_technical,
                        user_config_mapping,
                        activate_maapping,
                        belief_args,
                        fallback_config_path,
                    )
                    try:
                        # 重试任务的结果处理
                        user_id, forum_args, decision_result, post_response_args = (
                            retry_future.result(timeout=TIMEOUT_THRESHOLD)
                        )
                        forum_args_list.append((user_id, forum_args))
                        results.append((user_id, decision_result))
                        post_args_list.append((user_id, post_response_args))
                    except Exception as e:
                        print(f"[输入处理] 重试后仍失败，用户 {user_id}: {e}")

                except Exception as e:
                    # 其他异常处理
                    print(f"[输入处理] 处理用户 {user_id} 时出错: {e}")

        # ============================ Result File Saving ============================
        # Save trading decision results
        result_dir = os.path.join(f"{log_dir}/trading_records")
        os.makedirs(result_dir, exist_ok=True)
        result_file = os.path.join(
            result_dir, f"{current_date.strftime('%Y-%m-%d')}.json"
        )
        with open(result_file, "w", encoding="utf-8") as f:
            result_dict = {user_id: result for user_id, result in results}
            json.dump(result_dict, f, indent=4, ensure_ascii=False)

        # Save forum reaction records
        reaction_result_dir = os.path.join(f"{log_dir}/reaction_records")
        os.makedirs(reaction_result_dir, exist_ok=True)
        reaction_result_file = os.path.join(
            reaction_result_dir, f"{current_date.strftime('%Y-%m-%d')}.json"
        )
        with open(reaction_result_file, "w", encoding="utf-8") as f:
            reaction_result_dict = {
                user_id: reaction_result for user_id, reaction_result in forum_args_list
            }
            json.dump(reaction_result_dict, f, indent=4, ensure_ascii=False)

        # Save post creation records
        post_result_dir = os.path.join(f"{log_dir}/post_records")
        os.makedirs(post_result_dir, exist_ok=True)
        post_result_file = os.path.join(
            post_result_dir, f"{current_date.strftime('%Y-%m-%d')}.json"
        )
        with open(post_result_file, "w", encoding="utf-8") as f:
            post_result_dict = {
                user_id: post_result for user_id, post_result in post_args_list
            }
            json.dump(post_result_dict, f, indent=4, ensure_ascii=False)

        # ============================ Forum Post Processing ============================
        # Count number of successfully created posts
        successful_posts = 0
        if post_args_list:
            print(f"开始处理 {len(post_args_list)} 个用户的帖子发布...")  # English: Processing {len(post_args_list)} users' post creations...
            for user_id, post_response_args in post_args_list:
                try:
                    # Skip inactive users: log once and skip
                    if not activate_maapping.get(user_id, True):
                        logging.info(f"[inactive] 用户 {user_id} 未激活，跳过发帖")  # English: [inactive] user {user_id} not active, skipping post
                        continue

                    # Skip invalid post responses (inactive users or upstream errors)
                    if not isinstance(post_response_args, dict):
                        continue

                    required_keys = ("post", "type", "belief")
                    if not all(
                        k in post_response_args and post_response_args[k] is not None
                        for k in required_keys
                    ):
                        continue

                    # Create a new post record in the forum database
                    create_post_db(
                        user_id=user_id,
                        content=post_response_args["post"],  # 帖子内容  # English: post content
                        type=post_response_args["type"],  # 帖子类型  # English: post type
                        belief=str(post_response_args["belief"]),  # 用户信念值  # English: user's belief value
                        created_at=current_date,  # 创建时间  # English: creation timestamp
                        db_path=forum_db,  # 论坛数据库路径  # English: forum database path
                    )
                    successful_posts += 1
                except Exception as e:
                    print(f"[帖子处理] 用户 {user_id} 帖子创建失败: {e}")  # English: [post processing] user {user_id} post creation failed: {e}

            print(f"成功处理 {successful_posts}/{len(post_args_list)} 个用户的帖子发布")  # English: Successfully processed {successful_posts}/{len(post_args_list)} post creations

        # ============================ 交易系统更新 ============================
        # 根据是否为交易日选择不同的更新策略
        if is_trading_day:
            # 交易日：运行交易匹配系统，处理所有交易请求
            test_matching_system(
                current_date=current_date.strftime("%Y-%m-%d"),
                base_path=log_dir,
                db_path=user_db,
                json_file_path=f"{log_dir}/trading_records/{current_date.strftime('%Y-%m-%d')}.json",
            )
        else:
            # 非交易日：仅更新用户资料表（不处理交易）
            update_profiles_table_holiday(
                current_date=current_date.strftime("%Y-%m-%d"), db_path=user_db
            )

        # ============================ 论坛互动处理 ============================
        if not day_1st:
            # 非第一天：处理用户在论坛中的互动行为
            successful_actions = 0
            print(f"开始处理 {len(forum_args_list)} 个用户的论坛互动...")

            if forum_args_list:
                for user_id, forum_args in forum_args_list:
                    try:
                        # 检查论坛参数是否有效
                        if isinstance(forum_args, str):
                            print(
                                f"[论坛互动] 用户 {user_id} 的论坛参数错误: {forum_args}"
                            )
                            continue

                        # 异步执行论坛互动操作（点赞、评论等）
                        asyncio.run(
                            execute_forum_actions(
                                forum_args=forum_args,
                                db_path=forum_db,
                                user_id=user_id,
                                created_at=current_date,
                            )
                        )
                        successful_actions += 1
                    except Exception as e:
                        print(f"[论坛互动] 用户 {user_id} 处理失败: {e}")

            print(
                f"成功处理 {successful_actions}/{len(forum_args_list)} 个用户的论坛互动"
            )

            # 更新论坛帖子的评分（基于互动数据）
            update_posts_score_by_date_range(
                db_path=forum_db, end_date=current_date.strftime("%Y-%m-%d")
            )

        # 日期递增，进入下一天的模拟
        current_date += timedelta(days=1)


def parse_args():
    """
    Parse command-line arguments and configure simulation parameters.

    Returns:
        argparse.Namespace: Namespace object containing configuration values
    """
    parser = argparse.ArgumentParser(description="初始化并运行股票交易模拟系统")

    # ============================ Time Range Configuration ============================
    parser.add_argument(
        "--start_date",
        type=str,
        default="2023-06-15",
        help="模拟开始日期 (格式: YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end_date",
        type=str,
        default="2023-12-15",
        help="模拟结束日期 (格式: YYYY-MM-DD)",
    )

    # ============================ Database Configuration ============================
    parser.add_argument(
        "--forum_db",
        type=str,
        default="logs_100_0128_claude/forum_100.db",
        help="论坛数据库文件路径",
    )
    parser.add_argument(
        "--user_db",
        type=str,
        default="logs_100_0128_claude/user_100.db",
        help="用户数据库文件路径",
    )

    # ============================ Runtime Configuration ============================
    parser.add_argument("--debug", type=bool, default=False, help="是否开启调试模式")
    parser.add_argument(
        "--max_workers", type=int, default=50, help="并发处理的最大线程数"
    )
    parser.add_argument(
        "--log_dir", type=str, default="logs_100_0128_claude", help="日志文件保存目录"
    )

    # ============================ User Graph Configuration ============================
    parser.add_argument(
        "--user_graph_save_name",
        type=str,
        default="user_graph_logs_100_0128_claude",
        help="用户关系图保存文件名称",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.2,
        help="构建用户关系图的相似度阈值",
    )
    parser.add_argument(
        "--time_decay_factor",
        type=float,
        default=0.5,
        help="构建用户关系图的时间衰减因子",
    )
    parser.add_argument("--node", type=int, default=100, help="用户关系图中的节点数量")
    parser.add_argument(
        "--top_n_user", type=float, default=0.1, help="顶级用户所占比例"
    )

    # ============================ Trading Behavior Configuration ============================
    parser.add_argument(
        "--prob_of_technical",
        type=float,
        default=0.5,
        help="技术面噪声交易者的激活概率",
    )
    parser.add_argument(
        "--activate_prob", type=float, default=1.0, help="用户激活参与模拟的概率"
    )

    # ============================ Data File Configuration ============================
    parser.add_argument(
        "--belief_init_path",
        type=str,
        default="util/belief/belief_1000_0129.csv",
        help="用户初始信念值文件路径",
    )
    parser.add_argument(
        "--config_path", type=str, default="./config/api.yaml", help="API配置文件路径"
    )

    return parser.parse_args()


if __name__ == "__main__":
    """
    Main entry point: parse arguments and launch the simulation system
    """

    # ============================ Argument Parsing and Validation ============================
    args = parse_args()

    # Ensure the log directory exists
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
        print(f"创建日志目录: {args.log_dir}")  # English: Created log directory: {args.log_dir}

    # Print all configuration parameters
    print("\n=== 模拟配置参数 ===")  # English: === Simulation configuration parameters ===
    print(json.dumps(vars(args), indent=4, ensure_ascii=False))

    # ============================ Checkpoint Logic ============================
    # Decide whether to start from a checkpoint based on start date
    if args.start_date == "2023-06-15":
        checkpoint = False  # 从头开始，需要初始化所有数据
        print("模式: 从头开始模拟")  # English: Mode: start simulation from scratch
    else:
        checkpoint = True  # 从检查点继续，使用已有数据
        print(f"模式: 从检查点 {args.start_date} 继续模拟")  # English: Mode: resume from checkpoint {args.start_date}

    # ============================ Database Initialization ============================
    if not checkpoint:
        print("初始化论坛数据库...")  # English: Initializing forum database...
        init_db_forum(db_path=args.forum_db)
        print("论坛数据库初始化完成")  # English: Forum database initialization complete

    # ============================ Launch Simulation ============================
    print("\n=== 开始运行交易模拟系统 ===")  # English: === Starting trading simulation ===
    init_simulation(
        start_date=pd.Timestamp(args.start_date),
        end_date=pd.Timestamp(args.end_date),
        forum_db=args.forum_db,
        user_db=args.user_db,
        debug=args.debug,
        max_workers=args.max_workers,
        user_graph_save_name=args.user_graph_save_name,
        checkpoint=checkpoint,
        similarity_threshold=args.similarity_threshold,
        time_decay_factor=args.time_decay_factor,
        node=args.node,
        log_dir=args.log_dir,
        prob_of_technical=args.prob_of_technical,
        belief_init_path=args.belief_init_path,
        config_path=args.config_path,
        activate_prob=args.activate_prob,
    )
    print("\n=== 模拟系统运行完成 ===")  # English: === Simulation run complete ===
