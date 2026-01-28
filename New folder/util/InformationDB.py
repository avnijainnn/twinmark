"""
Information retrieval database module

This module implements a vector-similarity based information retrieval
system focused on fast retrieval and relevance analysis of text content
such as news articles and corporate announcements.

Key features:
- Text embedding: convert text to high-dimensional vectors via API
- Vector DB: high-performance similarity search using FAISS
- Batch processing: parallel processing for large datasets
- Multiple types: supports announcements, CCTV reports, long/short news
- Semantic search: relevance ranking using vector similarity

Architecture:
- Embedding layer: EmbeddingWorker handles text vectorization
- Index layer: FAISS index for fast nearest-neighbor search
- Data layer: metadata management and persistence
- Service layer: unified retrieval APIs

Supported data types:
- announcement: company announcements
- cctv: CCTV news content
- long_news: long-form news
- short_news: short news briefs

Use cases:
- investment information retrieval
- news relevance analysis
- announcement impact assessment
- market intelligence collection
- intelligent investment assistants
"""

# Standard library imports
import multiprocessing as mp
import os
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional

# Third-party library imports
import faiss
import numpy as np
import pandas as pd
import requests
import yaml
from tqdm.auto import tqdm

# Set multiprocessing start method
mp.set_start_method("spawn", force=True)


class EmbeddingWorker:
    """
    Worker for generating text embedding vectors

    This class calls external API services to convert text into high-
    dimensional embeddings. It supports multiple API keys for basic
    load balancing.

    Key features:
    - API configuration: load settings from a YAML file
    - Multi-key support: randomly choose API keys for requests
    - Text vectorization: convert text content to numeric vectors
    - Error handling: robust handling of API errors
    - Vector normalization: ensure consistent embedding shapes

    Attributes:
        config (Dict): API configuration
        api_keys (List): list of API keys
        model_name (str): embedding model name
        base_url (str): base URL for the API service

    Notes:
        - Random selection of API keys is used for simple load distribution
        - Handles vector dimensionality and shape edge cases
        - Includes exception handling and logging
    """

    def __init__(self, config_path: str = "config/embedding.yaml"):
        self.config = self._load_config(config_path)
        self.api_keys = self.config["api_key"]
        self.model_name = self.config["model_name"]
        self.base_url = self.config["base_url"]

    def _load_config(self, config_path: str) -> Dict:
        """Load API configuration from YAML file."""
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config

    def _get_random_api_key(self) -> str:
        """Randomly select an API key from the list."""
        return random.choice(self.api_keys)

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get embedding for a given text using the API."""
        if not text or not isinstance(text, str):
            return None

        try:
            # Prepare API request payload
            headers = {
                "Authorization": f"Bearer {self._get_random_api_key()}",  # Randomly select a key for each request
                "Content-Type": "application/json",
            }
            payload = {"input": text, "model": self.model_name}

            # Send request to the API
            response = requests.post(
                f"{self.base_url}/embeddings", headers=headers, json=payload
            )
            response.raise_for_status()  # Raise an error for bad responses

            # Parse the response
            embedding_data = response.json()
            embedding = np.array(embedding_data["data"][0]["embedding"])

            # Ensure 2D array
            if embedding.ndim == 1:
                embedding = embedding.reshape(1, -1)
            elif embedding.ndim > 2:
                embedding = embedding.squeeze()
                if embedding.ndim > 2:
                    raise ValueError(f"Invalid embedding shape: {embedding.shape}")
                if embedding.ndim == 1:
                    embedding = embedding.reshape(1, -1)

            return embedding

        except Exception as e:
            print(f"Error generating embedding for text '{text[:100]}...': {str(e)}")
            print(f"Error type: {type(e).__name__}")
            return None


class InformationDB:
    """
    Main class for the information retrieval database

    This class integrates text embedding, vector indexing, and metadata
    management to provide semantic search capabilities over news and
    announcement corpora.

    Architecture:
    1. Embedding layer: EmbeddingWorker handles text vectorization
    2. Index layer: FAISS index for fast similarity search
    3. Data layer: metadata management and persistence
    4. Service layer: unified retrieval APIs

    Key features:
    - Semantic search using vector similarity
    - Multiple news/announcement types supported
    - Batch processing for high throughput
    - Persistent storage of index and metadata
    - Performance optimizations: multiprocessing and caching

    Attributes:
        worker (EmbeddingWorker): embedding worker instance
        index (faiss.Index): FAISS index object
        metadata (List): list of document metadata
        database_dir (Path): directory for database files
        max_workers (int): maximum parallel workers

    Example:
        >>> db = InformationDB("config/embedding.yaml", "data/news_db")
        >>> db.load_database()
        >>> results = db.search_news(start_date, end_date, "market trends", top_k=5)
    """

    def __init__(self, config_path: str = "config/embedding.yaml", database_dir: str = "data/news_db", max_workers: int = 4):
        """
        Initialize the InformationDB instance.

        Args:
            config_path (str): Path to embedding API configuration YAML.
            database_dir (str): Directory where index and metadata are stored.
            max_workers (int): Maximum number of parallel workers for batch processing.
        """
        # Initialize embedding worker and storage attributes
        self.worker = EmbeddingWorker(config_path)
        self.index = None
        self.metadata = []
        self.database_dir = Path(database_dir)
        if not self.database_dir.exists():
            self.database_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.database_dir / "index.pkl"
        self.metadata_path = self.database_dir / "metadata.pkl"
        self.max_workers = max_workers

    def process_batch(self, batch: List[Dict], news_type: str) -> List[tuple]:
        """
        Process a batch of news records and return embeddings with metadata.

        Args:
            batch (List[Dict]): List of row dicts containing news records.
            news_type (str): Type of news ('announcement', 'cctv', 'long_news', 'short_news').

        Returns:
            List[tuple]: List of (embedding, metadata) tuples for successful embeddings.
        """
        results = []
        for row in tqdm(batch, desc="Processing items", leave=False):
            embedding = self.worker.get_embedding(row.get("content", ""))
            if embedding is not None:
                metadata = {
                    "content": row.get("content", ""),
                    "title": row.get("title", ""),
                    "type": news_type,
                }
                # Handle date and type-specific fields
                if news_type == "announcement":
                    metadata.update(
                        {
                            "datetime": row.get("ann_date"),
                            "ts_code": row.get("ts_code"),
                            "stock_name": row.get("name"),
                            "industry": row.get("industry"),
                        }
                    )
                elif news_type == "cctv":
                    metadata.update({"datetime": row.get("date")})
                else:
                    # long_news and short_news
                    metadata.update({"datetime": row.get("datetime"), "source": row.get("source")})

                results.append((embedding, metadata))
        return results

    def process_file(self, file_path: str) -> Optional[List[tuple]]:
        # Determine news type from the file path
        df = pd.read_csv(file_path)
        if "ann_" in file_path:
            news_type = "announcement"
        elif "cctv_news" in file_path:
            news_type = "cctv"
        elif "long_news" in file_path:
            news_type = "long_news"
        elif "short_news" in file_path:
            news_type = "short_news"
        else:
            print(f"Unknown file type: {file_path}")  # English: Unknown file type
            return None

        # Convert to list of dicts and process
        records = df.to_dict("records")
        return self.process_batch(records, news_type)

    def build_database(
        self, data_path: str, batch_size: int = 32, folder_name: str = "2023_new"
    ):
        if self.load_database():
            print("Loaded existing database from disk")
            return

        files = []
        for year_dir, year_subdirs, _ in os.walk(data_path):
            if os.path.basename(year_dir) == folder_name:
                for month_dir in year_subdirs:
                    month_path = os.path.join(year_dir, month_dir)
                    for date_dir, _, filenames in os.walk(month_path):
                        for file in filenames:
                            if file.startswith(
                                ("ann_", "cctv_news_", "long_news_", "short_news_")
                            ):
                                files.append((os.path.join(date_dir, file), batch_size))

        all_embeddings = []
        pbar = tqdm(total=len(files), desc="Processing files", position=0)

        for file_path, batch_size in files:
            file_results = self.process_file(file_path)
            if file_results:
                embeddings, metadata = zip(*file_results)
                all_embeddings.extend(embeddings)
                self.metadata.extend(metadata)
            pbar.update(1)

        pbar.close()

        if all_embeddings:
            print("Building FAISS index...")
            all_embeddings = np.vstack(all_embeddings)
            self.index = faiss.IndexFlatL2(all_embeddings.shape[1])
            self.index.add(all_embeddings)
            print("Saving database to disk...")
            self.save_database()

    def save_database(self):
        """Save the FAISS index and metadata to disk"""
        try:
            with open(self.index_path, "wb") as f:
                pickle.dump(self.index, f)
            with open(self.metadata_path, "wb") as f:
                pickle.dump(self.metadata, f)
            return True
        except Exception as e:
            print(f"Error saving database: {e}")
            return False

    def load_database(self):
        """Load the FAISS index and metadata from disk"""
        try:
            if not (self.index_path.exists() and self.metadata_path.exists()):
                return False

            with open(self.index_path, "rb") as f:
                self.index = pickle.load(f)
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
            return True
        except Exception as e:
            print(f"Error loading database: {e}")
            return False

    def search_announcements(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        query: str,
        ts_code: str = None,
        top_k=3,
    ):
        """
        Search company announcements within a date range.
        """
        query_emb = self.get_text_embedding(query)
        if query_emb is None or self.index is None:
            return []
        distances, indices = self.index.search(query_emb, self.index.ntotal)
        results = []
        for i, idx in enumerate(indices[0]):
            meta = self.metadata[idx]
            if meta["type"] != "announcement" or not (
                start_date <= pd.to_datetime(meta["datetime"]) <= end_date
            ):
                continue
            if ts_code is not None and meta["ts_code"] != ts_code:
                continue
            results.append(
                {
                    "distance": distances[0][i],
                    "content": meta["content"],
                    "title": meta["title"],
                    "datetime": pd.to_datetime(meta["datetime"]),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_news(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        query: str,
        top_k=3,
        type=None,
    ):
        """
        Search news articles within a date range.
        """
        query_emb = self.get_text_embedding(query)
        if query_emb is None or self.index is None:
            return []
        distances, indices = self.index.search(query_emb, self.index.ntotal)
        results = []
        for i, idx in enumerate(indices[0]):
            meta = self.metadata[idx]
            if (
                meta["type"] != "announcement"
                and start_date <= pd.to_datetime(meta["datetime"]) <= end_date
                and (type is None or meta["type"] == type)
            ):
                results.append(
                    {
                        "distance": distances[0][i],
                        "content": meta["content"],
                        "title": meta["title"],
                        "datetime": pd.to_datetime(meta["datetime"]),
                        "type": meta["type"],
                    }
                )
                if len(results) >= top_k:
                    break
        return results

    def search_news_batch(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        queries: List[str],
        top_k: int = 3,
        type: Optional[str] = None,
    ) -> List[List[Dict]]:
        """Batch news search — efficient multi-query processing.

        This method performs high-throughput batch news retrieval for multiple
        queries at once, improving efficiency for scenarios where many
        keywords need to be searched.

        Performance features:
        1. Batch vectorization: converts multiple queries to embeddings at once
        2. Parallel retrieval: uses FAISS batch search capabilities
        3. Result grouping: groups results per query
        4. Memory optimization: efficient handling of vector arrays
        5. Fault tolerance: filters out invalid queries and embeddings

        Args:
            start_date (pd.Timestamp): search start date
            end_date (pd.Timestamp): search end date
            queries (List[str]): list of query strings
            top_k (int): max results per query (default 3)
            type (Optional[str]): optional news type filter

        Returns:
            List[List[Dict]]: list of result lists; each inner list corresponds
            to one query and contains dicts with keys: distance, content,
            title, datetime, type.

        Notes:
            - Query order corresponds to result order
            - Invalid embeddings are automatically filtered
            - Supports flexible news type filtering
            - Batch processing yields significant speedups
        """
        if not queries or self.index is None:
            return []

        # 1. 将所有 query 转换为 embedding
        query_embs = [self.get_text_embedding(query) for query in queries]
        # 过滤掉 None 的embedding
        valid_queries_and_embs = [
            (q, emb) for q, emb in zip(queries, query_embs) if emb is not None
        ]
        if not valid_queries_and_embs:
            return []
        valid_queries, query_embs = zip(*valid_queries_and_embs)
        query_embs = list(query_embs)

        # 如果没有embedding，直接返回
        if not query_embs:
            return []

        # 1.5 转换为numpy数组
        query_embs_np = np.array(query_embs, dtype=np.float32)
        query_embs_np = query_embs_np.reshape(
            query_embs_np.shape[0], -1
        )  # 将 (2, 1, 1024) 转换为 (2, 1024)

        # 2. 使用 Faiss 进行批量查询
        distances, indices = self.index.search(query_embs_np, 1000)

        # 3. 处理查询结果
        all_results = []
        for i, query in enumerate(valid_queries):
            results = []
            for j, idx in enumerate(indices[i]):
                meta = self.metadata[idx]
                if (
                    meta["type"] != "announcement"
                    and start_date <= pd.to_datetime(meta["datetime"]) <= end_date
                    and (type is None or meta["type"] == type)
                ):
                    results.append(
                        {
                            "distance": distances[i][j],
                            "content": meta["content"],
                            "title": meta["title"],
                            "datetime": pd.to_datetime(meta["datetime"]),
                            "type": meta["type"],
                        }
                    )
                    if len(results) >= top_k:
                        break
            all_results.append(results)
        return all_results
