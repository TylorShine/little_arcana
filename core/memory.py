import os
import uuid
import math
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models
from .config import LittleArcanaConfig

class TieredMemoryOrchestrator:
    def __init__(self, config: LittleArcanaConfig):
        self.config = config
        if os.path.isdir(config.qdrant_path):
            if os.path.exists(os.path.join(config.qdrant_path, ".lock")):
                os.remove(os.path.join(config.qdrant_path, ".lock"))
        if config.qdrant_path != ":memory:":
            os.makedirs(config.qdrant_path, exist_ok=True)
        self.client = QdrantClient(path=config.qdrant_path) if config.qdrant_path != ":memory:" else QdrantClient(location=":memory:")
        self.l2_col, self.l3_col = "titans_l2", "titans_l3"
        self._init_collections()

    def _init_collections(self):
        for col in [self.l2_col, self.l3_col]:
            if not self.client.collection_exists(col):
                self.client.create_collection(
                    collection_name=col,
                    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
                )

    def _get_namespace_filter(self, namespaces: List[str]) -> models.Filter:
        if isinstance(namespaces, str):
            namespaces = [namespaces]
        return models.Filter(
            should=[
                models.FieldCondition(key="namespace", match=models.MatchValue(value=ns))
                for ns in namespaces
            ]
        )

    def get_l2_count(self, namespace: str) -> int:
        return self.client.count(collection_name=self.l2_col, count_filter=self._get_namespace_filter(namespace)).count

    def store_l2(self, vector: List[float], text: str, namespace: str, source_text: str = "", history: List[Dict[str, str]] = None):
        payload = {
            "text": text, "namespace": namespace,
            "timestamp": datetime.now(timezone.utc).timestamp(), "access_count": 0,
            "source_text": source_text,
            "history": history or []
        }
        self.client.upsert(collection_name=self.l2_col, points=[models.PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)])

    def archive_oldest_l2(self, namespace: str):
        points, _ = self.client.scroll(collection_name=self.l2_col, scroll_filter=self._get_namespace_filter(namespace), limit=100, with_vectors=True)
        if not points: return

        now = datetime.now(timezone.utc).timestamp()
        scored = []
        for p in points:
            age_hours = (now - p.payload.get('timestamp', now)) / 3600
            score = p.payload.get('access_count', 0) - (age_hours * self.config.decay_rate)
            scored.append((score, p))
        
        target = min(scored, key=lambda x: x[0])[1]
        self.client.upsert(collection_name=self.l3_col, points=[target])
        self.client.delete(collection_name=self.l2_col, points_selector=models.PointIdsList(points=[target.id]))

    def get_nearest_neighbor(self, query_vector: List[float], namespace: str) -> Tuple[Optional[List[float]], float, Optional[Dict[str, Any]]]:
        res = self.client.query_points(
            collection_name=self.l2_col, query=query_vector, 
            query_filter=self._get_namespace_filter(namespace), limit=1, with_vectors=True, with_payload=True
        ).points
        if res and hasattr(res[0], 'vector') and res[0].vector is not None:
            return res[0].vector, res[0].score, res[0].payload
        return None, 0.0, None

    def retrieve(self, query_vector: List[float], namespaces: List[str], limit: int = 5) -> str:
        q_filter = self._get_namespace_filter(namespaces)
        # Increase limit for initial retrieval to allow for better decay-based filtering
        l2_res = self.client.query_points(collection_name=self.l2_col, query=query_vector, query_filter=q_filter, limit=limit * 2).points
        l3_res = self.client.query_points(collection_name=self.l3_col, query=query_vector, query_filter=q_filter, limit=limit * 2).points
        
        now = datetime.now(timezone.utc).timestamp()
        scored = []
        for res, is_l2 in [(r, True) for r in l2_res] + [(r, False) for r in l3_res]:
            delta_t = (now - res.payload.get('timestamp', now)) / 3600
            decay = self.config.decay_rate if is_l2 else self.config.decay_rate * 1.5 
            # Improved scoring: combine similarity score with time decay
            final_score = res.score * math.exp(-decay * delta_t)
            scored.append((final_score, res, is_l2))

        scored.sort(key=lambda x: x[0], reverse=True)
        context = []
        for _, res, is_l2 in scored[:limit]:
            text = res.payload['text']
            source = res.payload.get('source_text', '')
            timestamp = datetime.fromtimestamp(res.payload.get('timestamp', now), tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
            
            header = f"[{'Active' if is_l2 else 'Archived'}] ({timestamp})"
            if source:
                context.append(f"{header} {text}\nSource: {source}")
            else:
                context.append(f"{header} {text}")
                
            if is_l2:
                # Increment access count for L2 items
                self.client.set_payload(collection_name=self.l2_col, payload={"access_count": res.payload.get('access_count', 0) + 1}, points=[res.id])
        return "\n---\n".join(context)

    def get_l2_memory(self, namespace: str) -> List[Dict[str, Any]]:
        results, _ = self.client.scroll(
            collection_name=self.l2_col,
            scroll_filter=self._get_namespace_filter(namespace),
            limit=100,
            with_payload=True
        )
        return [{"text": r.payload["text"], "source_text": r.payload.get("source_text", ""), "history": r.payload.get("history", [])} for r in results]

    def get_memory_by_text(self, text: str, namespace: str) -> Optional[models.Record]:
        results, _ = self.client.scroll(
            collection_name=self.l2_col,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace)),
                    models.FieldCondition(key="text", match=models.MatchValue(value=text))
                ]
            ),
            limit=1,
            with_payload=True
        )
        return results[0] if results else None

    def delete_l2_memory(self, text: str, namespace: str):
        self.client.delete(
            collection_name=self.l2_col,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace)),
                        models.FieldCondition(key="text", match=models.MatchValue(value=text))
                    ]
                )
            )
        )
        
    def edit_l2_memory(self, old_text: str, new_text: str, namespace: str, source_text: str = ""):
        record = self.get_memory_by_text(old_text, namespace)
        if record:
            payload = record.payload
            payload["text"] = new_text
            if source_text:
                payload["source_text"] = source_text
            self.client.set_payload(
                collection_name=self.l2_col,
                payload=payload,
                points=[record.id]
            )
