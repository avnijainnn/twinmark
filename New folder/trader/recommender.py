"""
Stock recommender module

This module implements an intelligent stock recommender based on a
stock co-occurrence graph. Key features:
- Build relationships between stocks from portfolio/group data
- Recommend related stocks based on a user's current holdings
- Cache the relation graph to improve performance
- Validate and filter candidate stocks

Core idea:
Construct a graph of stock relationships by analyzing group/portfolio data.
If two stocks frequently appear together, they are considered related and
can be recommended to users holding one of them.

Use cases:
- Portfolio diversification suggestions
- Discovering related securities
- Risk diversification strategy support
"""

# Standard library imports
import os
import pickle
from collections import defaultdict

# Third-party library imports
import pandas as pd


class StockRecommender:
    """
    StockRecommender class

    Provides stock recommendations based on historical co-occurrence in
    portfolio/group data. The recommender constructs a relation graph where
    nodes are stock codes and edges represent frequent co-occurrence.

    Features:
    - Build stock relation graph from dataset
    - Recommend related stocks given a user's holdings
    - Cache graph using pickle to speed up subsequent runs
    - Validate recommended stocks against a list of tradable symbols

    Attributes:
        file_path (str): path to portfolio/group data file
        cache_dir (str): directory for cache files
        stock_path (str): path to stock profile CSV used for validation
        stock_relations (dict): mapping stock -> related stocks
        valid_stocks (list): list of valid tradable stock codes

    Example:
        >>> recommender = StockRecommender()
        >>> recommendations = recommender.recommend_portfolio(['000001', '000002'], top_n=3)
        >>> print(recommendations)  # prints recommended stock codes
    """

    def __init__(
        self,
        file_path: str = "data/guba_data.csv",
        cache_dir: str = "trader/cache",
        stock_path: str = "data/stock_profile.csv",
    ):
        """
        Initialize the stock recommender system

        Args:
            file_path (str): Path to portfolio/group data file containing stock groups
            cache_dir (str): Cache directory to store the built relation graph
            stock_path (str): Path to the valid stock list file used to validate stock codes
        """
        # ============================ Path configuration ============================
        self.file_path = file_path  # Path to portfolio/group data file
        self.cache_dir = cache_dir  # Cache directory for graph files
        self.stock_path = stock_path  # Path to valid stock profile CSV

        # ============================ Core data initialization ============================
        # Load or build stock relation graph (prefer cache)
        self.stock_relations = self._load_or_build_stock_relations()
        # Get list of valid stock codes used to validate recommendations
        self.valid_stocks = self._get_valid_stocks()

    def _get_valid_stocks(self):
        """
        Get the list of all valid stock codes in the system

        Reads the stock profile file and returns a deduplicated list of valid
        tradable stock codes used to validate recommendation candidates.

        Returns:
            list: deduplicated list of valid stock codes (no empty values)

        Note:
            - Filters out empty values and duplicates
            - Stock codes are taken from the `stock_id` column in `stock_profile.csv`
        """
        df = pd.read_csv(self.stock_path)
        return df["stock_id"].dropna().unique().tolist()  # Return all valid stock codes

    def _load_or_build_stock_relations(self):
        """
        Load or build the stock relation graph

        Prefer loading a pre-built relation graph from cache. If the cache
        does not exist, build the graph from the source data and save it to
        cache. Using the cache significantly speeds up startup.

        Returns:
            dict: stock relation graph in the format {stock_code: [related_stocks]}

        Note:
            - Cache file is stored using pickle format
            - Cache directory is created automatically if missing
            - Building the graph can be time-consuming; use cache when possible
        """
        # Ensure cache directory exists
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, "stock_relations.pkl")

        # 尝试从缓存加载
        if os.path.exists(cache_file):
            # print("Loading stock relation graph from cache...")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        # Cache does not exist: build the graph and save to cache
        # print("Building stock relation graph and saving to cache...")
        stock_relations = self._build_stock_relations()
        with open(cache_file, "wb") as f:
            pickle.dump(stock_relations, f)
        return stock_relations

    def _build_stock_relations(self):
        """
        Build the stock co-occurrence relation graph

        Construct a network of relationships between stocks by analyzing
        portfolio/group data. If two stocks frequently appear together in
        the same portfolio, they are considered related.

        Algorithm steps:
        1. Load portfolio/group data
        2. Filter out invalid stock codes
        3. Group stocks by portfolio/group identifier
        4. Build bidirectional relations between stocks in the same group

        Returns:
            defaultdict: relation graph in the format {stock_code: [related_stocks]}

        Raises:
            ValueError: raised when the filtered dataset is empty

        Note:
            - Relations are bidirectional: if A relates to B, B relates to A
            - Only valid stock codes are processed to ensure useful recommendations
        """
        df = pd.read_csv(self.stock_path)

        # Get the list of valid stock codes and filter the dataset accordingly
        valid_stocks = self._get_valid_stocks()
        df = df[df["stkcd"].isin(valid_stocks)]  # keep only valid stock codes

        # Validate filtered data
        if len(df) == 0:
            # Runtime error string kept as-is for backward compatibility.
            # English: "Filtered data is empty; please check stock code prefixes."
            raise ValueError("过滤后数据为空，请检查股票代码前缀是否正确。")

        # Group stocks by portfolio/group name
        group_to_stocks = defaultdict(list)
        for _, row in df.iterrows():
            # Note: CSV uses Chinese header '组合名称' for group name
            group_to_stocks[row["组合名称"]].append(row["stkcd"])

        # Build the stock relation graph - stocks inside the same group are related
        stock_relations = defaultdict(list)
        for stocks in group_to_stocks.values():
            # For each pair of stocks in the group, add bidirectional relations
            for i in range(len(stocks)):
                for j in range(i + 1, len(stocks)):
                    stock_relations[stocks[i]].append(stocks[j])
                    stock_relations[stocks[j]].append(stocks[i])

        return stock_relations

    def recommend_portfolio(self, input_portfolio: list, top_n: int = 3) -> list:
        """
        Recommend related stocks based on a user's portfolio

        Given the user's current holdings, recommend related stocks using the
        stock relation graph. The recommendation logic is based on historical
        co-occurrence: stocks that often appear together in portfolios are
        treated as related.

        Algorithm steps:
        1. Iterate over each stock in the user's holdings
        2. Collect stocks related to those holdings
        3. Exclude stocks the user already holds
        4. Validate candidate stocks
        5. Return the top-N recommendations

        Args:
            input_portfolio (list): list of stock codes the user currently holds
            top_n (int): number of recommended stocks to return (default 3)

        Returns:
            list: recommended stock codes (up to top_n)

        Note:
            - Does not recommend stocks already in the user's portfolio
            - Recommendation results are validated to ensure tradability
            - If fewer than top_n related stocks exist, return all available
        """
        # Collect all related stocks
        related_stocks = set()
        for stock in input_portfolio:
            if stock in self.stock_relations:
                related_stocks.update(self.stock_relations[stock])

        # Exclude stocks the user already holds
        related_stocks = related_stocks - set(input_portfolio)

        # Filter recommendation results to include only valid/tradable stocks
        related_stocks = [stock for stock in related_stocks if stock in self.valid_stocks]

        # Return top-N recommendations
        return list(related_stocks)[:top_n]
