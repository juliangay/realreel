import os
import logging
from datetime import datetime, timezone
from typing import Any
from icp import ICP, ReferenceItem, ResonanceProfile

logger = logging.getLogger(__name__)


class MemoryStore:
    """MongoDB Atlas + Voyage embeddings continual-learning store.

    Collections (partitioned by ICP name):
    - references: {icp, url, platform, transcript, engagement, embedding}
    - resonance: versioned ResonanceProfiles per ICP
    - runs: {icp, job_id, iteration, scores, output_paths, engagement?}
    """

    def __init__(self):
        self._client = None
        self._db = None
        self._voyage = None

    @property
    def db(self):
        if self._db is None:
            uri = os.environ.get("MONGODB_URI")
            if not uri:
                logger.warning("MONGODB_URI not set — memory store disabled")
                return None
            try:
                from pymongo import MongoClient
                self._client = MongoClient(uri)
                self._db = self._client["video_factory"]
                logger.info("Connected to MongoDB Atlas")
            except Exception as e:
                logger.error(f"MongoDB connection failed: {e}")
                return None
        return self._db

    @property
    def voyage(self):
        if self._voyage is None:
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                logger.warning("VOYAGE_API_KEY not set — embeddings disabled")
                return None
            try:
                import voyageai
                self._voyage = voyageai.Client(api_key=api_key)
                logger.info("Voyage AI client initialized")
            except Exception as e:
                logger.error(f"Voyage init failed: {e}")
                return None
        return self._voyage

    def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Generate embeddings via Voyage."""
        if not self.voyage or not texts:
            return None
        try:
            result = self.voyage.embed(texts, model="voyage-3")
            return result.embeddings
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return None

    # === References ===

    def store_references(self, icp_name: str, references: list[ReferenceItem]) -> None:
        """Store reference corpus for an ICP."""
        if not self.db:
            return

        col = self.db["references"]

        # Generate embeddings for transcripts
        texts = [r.transcript or r.title or r.url for r in references]
        embeddings = self._embed(texts)

        docs = []
        for i, ref in enumerate(references):
            doc = ref.to_dict()
            doc["icp"] = icp_name
            doc["stored_at"] = datetime.now(timezone.utc)
            if embeddings and i < len(embeddings):
                doc["embedding"] = embeddings[i]
            docs.append(doc)

        try:
            # Upsert by URL + ICP
            for doc in docs:
                col.update_one(
                    {"icp": icp_name, "url": doc["url"]},
                    {"$set": doc},
                    upsert=True,
                )
            logger.info(f"Stored {len(docs)} references for ICP '{icp_name}'")
        except Exception as e:
            logger.error(f"Failed to store references: {e}")

    def get_references(self, icp_name: str, limit: int = 20) -> list[ReferenceItem]:
        """Retrieve stored references for an ICP."""
        if not self.db:
            return []
        try:
            col = self.db["references"]
            docs = list(col.find({"icp": icp_name}).sort("stored_at", -1).limit(limit))
            return [
                ReferenceItem(
                    url=d.get("url", ""),
                    platform=d.get("platform", ""),
                    title=d.get("title", ""),
                    transcript=d.get("transcript", ""),
                    engagement=d.get("engagement", {}),
                )
                for d in docs
            ]
        except Exception as e:
            logger.error(f"Failed to get references: {e}")
            return []

    def find_similar_references(self, icp_name: str, query: str, limit: int = 5) -> list[ReferenceItem]:
        """Find semantically similar references using Voyage embeddings."""
        if not self.db or not self.voyage:
            return []
        try:
            query_emb = self._embed([query])
            if not query_emb:
                return []

            col = self.db["references"]
            # If Atlas Vector Search index exists, use it
            # Otherwise fall back to regular query
            try:
                results = col.aggregate([
                    {
                        "$vectorSearch": {
                            "index": "reference_embedding_index",
                            "path": "embedding",
                            "queryVector": query_emb[0],
                            "numCandidates": limit * 10,
                            "limit": limit,
                            "filter": {"icp": icp_name},
                        }
                    }
                ])
                docs = list(results)
            except Exception:
                # Fallback if vector search not configured
                docs = list(col.find({"icp": icp_name}).limit(limit))

            return [
                ReferenceItem(
                    url=d.get("url", ""),
                    platform=d.get("platform", ""),
                    title=d.get("title", ""),
                    transcript=d.get("transcript", ""),
                    engagement=d.get("engagement", {}),
                )
                for d in docs
            ]
        except Exception as e:
            logger.error(f"Similar reference search failed: {e}")
            return []

    # === Resonance Profiles ===

    def store_resonance(self, icp_name: str, profile: ResonanceProfile) -> None:
        """Store a versioned resonance profile."""
        if not self.db:
            return
        try:
            col = self.db["resonance"]
            doc = profile.to_dict()
            doc["icp"] = icp_name
            doc["stored_at"] = datetime.now(timezone.utc)
            col.insert_one(doc)
            logger.info(f"Stored resonance profile for ICP '{icp_name}'")
        except Exception as e:
            logger.error(f"Failed to store resonance profile: {e}")

    def get_latest_resonance(self, icp_name: str) -> ResonanceProfile | None:
        """Get the most recent resonance profile for an ICP."""
        if not self.db:
            return None
        try:
            col = self.db["resonance"]
            doc = col.find_one({"icp": icp_name}, sort=[("stored_at", -1)])
            if doc:
                return ResonanceProfile.from_dict(doc)
            return None
        except Exception as e:
            logger.error(f"Failed to get resonance profile: {e}")
            return None

    # === Runs ===

    def store_run(self, icp_name: str, job_id: str,
                  iterations: list[dict], best_outputs: dict) -> None:
        """Store a completed run with all iterations."""
        if not self.db:
            return
        try:
            col = self.db["runs"]
            doc = {
                "icp": icp_name,
                "job_id": job_id,
                "iterations": iterations,
                "best_outputs": best_outputs,
                "stored_at": datetime.now(timezone.utc),
            }
            col.insert_one(doc)
            logger.info(f"Stored run {job_id} for ICP '{icp_name}'")
        except Exception as e:
            logger.error(f"Failed to store run: {e}")

    def get_best_runs(self, icp_name: str, limit: int = 5) -> list[dict]:
        """Get the best-scoring runs for an ICP to inform future generation."""
        if not self.db:
            return []
        try:
            col = self.db["runs"]
            runs = list(col.find({"icp": icp_name}).sort("stored_at", -1).limit(limit))
            # Clean MongoDB _id
            for r in runs:
                r.pop("_id", None)
            return runs
        except Exception as e:
            logger.error(f"Failed to get runs: {e}")
            return []

    def update_engagement(self, job_id: str, engagement: dict) -> None:
        """Update a run with post-publication engagement metrics."""
        if not self.db:
            return
        try:
            col = self.db["runs"]
            col.update_one(
                {"job_id": job_id},
                {"$set": {"engagement": engagement, "engagement_at": datetime.now(timezone.utc)}},
            )
            logger.info(f"Updated engagement for run {job_id}")
        except Exception as e:
            logger.error(f"Failed to update engagement: {e}")
