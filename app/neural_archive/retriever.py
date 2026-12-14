"""Motor de recuperación híbrida y contexto RAG seguro para SERAPH Neural Archive.

Combina:
1. Coincidencia textual exacta/BM25 vía SQLite FTS5.
2. Similitud semántica coseno (embeddings locales ONNX multilingual-e5-small o respaldo TF-IDF/SVD).
3. Relevancia por propiedades YAML, dominio, procedencia y estado de validación.
4. Proximidad en el grafo de relaciones semánticas explícitas (`depends_on`, `requires`, `contradicts`, etc.).

Todos los pasajes devueltos para RAG pasan por la barrera anti-inyección (`sanitize_retrieved_passage`),
de modo que el contenido de la bóveda se trata estrictamente como dato documental citado y nunca como orden.
"""
from __future__ import annotations

import time
from typing import Any

from .embeddings import EmbeddingManager
from .indexer import ArchiveIndexer
from .schema import sanitize_retrieved_passage


class HybridArchiveRetriever:
    def __init__(self, indexer: ArchiveIndexer, embeddings: EmbeddingManager):
        self.indexer = indexer
        self.embeddings = embeddings

    def search(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        limit: int = 12,
        include_graph_expansion: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        flt = dict(filters or {})
        domain = flt.get("domain")
        entity_type = flt.get("entity_type") or flt.get("type")
        project = flt.get("project")
        status = flt.get("status")
        include_templates = bool(flt.get("include_templates", False))

        q = (query or "").strip()
        if not q:
            notes = self.indexer.list_notes(
                domain=domain,
                entity_type=entity_type,
                project=project,
                status=status,
                include_templates=include_templates,
                limit=limit,
            )
            return {
                "ok": True,
                "query": q,
                "results": [
                    {
                        "note_id": n["note_id"],
                        "rel_path": n["rel_path"],
                        "title": n["title"],
                        "entity_type": n["entity_type"],
                        "domain": n["domain"],
                        "status": n["status"],
                        "project": n["project"],
                        "validated": n["validated"],
                        "provenance": n["provenance"],
                        "updated": n["updated"],
                        "revision": n["revision"],
                        "hybrid_score": 1.0,
                        "scores": {"fts": 0.0, "semantic": 0.0, "property": 1.0, "graph": 0.0},
                        "snippet": (n["body"] or "")[:240],
                    }
                    for n in notes
                ],
                "model_id": self.embeddings.status()["active_model"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        fts_hits = self.indexer.search_fts(
            q,
            domain=domain,
            entity_type=entity_type,
            project=project,
            status=status,
            include_templates=include_templates,
            limit=max(20, limit * 2),
        )
        sem_hits = self.embeddings.semantic_search(q, top_k=max(25, limit * 3))

        merged: dict[str, dict[str, Any]] = {}

        def _passes_filters(item: dict[str, Any]) -> bool:
            if domain and str(item.get("domain", "")).lower() != str(domain).lower():
                return False
            if entity_type and str(item.get("entity_type", "")).lower() != str(entity_type).lower():
                return False
            if project and str(item.get("project", "")).lower() != str(project).lower():
                return False
            if status and str(item.get("status", "")).lower() != str(status).lower():
                return False
            return True

        for h in fts_hits:
            nid = h["note_id"]
            merged[nid] = {
                **h,
                "semantic_score": 0.0,
                "graph_score": 0.0,
                "property_score": 0.0,
                "matched_passage": h.get("snippet", ""),
            }

        for h in sem_hits:
            if not _passes_filters(h):
                continue
            nid = h["note_id"]
            if nid not in merged:
                merged[nid] = {
                    **h,
                    "fts_score": 0.0,
                    "graph_score": 0.0,
                    "property_score": 0.0,
                    "snippet": (h.get("matched_passage") or "")[:260],
                }
            else:
                merged[nid]["semantic_score"] = h["semantic_score"]
                if h.get("matched_passage"):
                    merged[nid]["matched_passage"] = h["matched_passage"]

        # Expansión por grafo semántico desde los mejores 4 candidatos (1 salto)
        if include_graph_expansion and merged:
            seeds = sorted(
                merged.values(),
                key=lambda x: 0.55 * x["fts_score"] + 0.45 * x["semantic_score"],
                reverse=True,
            )[:4]
            for seed in seeds:
                seed_strength = max(seed["fts_score"], seed["semantic_score"])
                for nb in self.indexer.get_neighbors(seed["note_id"], hops=1):
                    if not _passes_filters(nb):
                        continue
                    rel_w = 0.85 if nb["relation"] in {"depends_on", "requires", "contradicts", "derives_from", "supports"} else 0.55
                    if nb.get("ai_proposed") and not nb.get("verified"):
                        rel_w *= 0.65
                    g_boost = round(min(1.0, seed_strength * rel_w), 5)
                    nb_id = nb["note_id"]
                    if nb_id in merged:
                        merged[nb_id]["graph_score"] = max(merged[nb_id]["graph_score"], g_boost)
                    else:
                        full_nb = self.indexer.get_note(nb_id)
                        if full_nb and (include_templates or not full_nb["is_template"]):
                            merged[nb_id] = {
                                "note_id": nb_id,
                                "rel_path": full_nb["rel_path"],
                                "title": full_nb["title"],
                                "entity_type": full_nb["entity_type"],
                                "domain": full_nb["domain"],
                                "status": full_nb["status"],
                                "epistemic_status": full_nb["epistemic_status"],
                                "project": full_nb["project"],
                                "validated": full_nb["validated"],
                                "provenance": full_nb["provenance"],
                                "updated": full_nb["updated"],
                                "revision": full_nb["revision"],
                                "fts_score": 0.0,
                                "semantic_score": 0.0,
                                "graph_score": g_boost,
                                "property_score": 0.0,
                                "snippet": (full_nb["body"] or "")[:240],
                                "matched_passage": (full_nb["body"] or "")[:400],
                                "graph_via": f"{seed['note_id']} -[{nb['relation']}]-> {nb_id}",
                            }

        # Puntuación por propiedades, procedencia y fusión híbrida
        q_low = q.lower()
        results: list[dict[str, Any]] = []
        for item in merged.values():
            p_score = 0.0
            if q_low in str(item.get("title") or "").lower():
                p_score += 0.45
            if item.get("validated"):
                p_score += 0.2
            if item.get("epistemic_status") in {"established", "deduction", "experimental-result"}:
                p_score += 0.15
            if item.get("provenance"):
                p_score += 0.1
            if item.get("entity_type") in {"milestone", "contradiction", "hypothesis", "competency", "concept", "equation", "theorem"}:
                p_score += 0.1
            p_score = min(1.0, p_score)
            item["property_score"] = round(p_score, 4)

            hybrid = (
                0.44 * float(item.get("fts_score", 0.0))
                + 0.34 * float(item.get("semantic_score", 0.0))
                + 0.12 * float(item.get("graph_score", 0.0))
                + 0.10 * p_score
            )
            # Penalizar ligeramente índices genéricos repetitivos frente a contenido sustantivo
            if str(item.get("rel_path", "")).lower().endswith(("índice.md", "indice.md")):
                hybrid *= 0.65
            item["hybrid_score"] = round(hybrid, 5)
            item["scores"] = {
                "fts": round(float(item.get("fts_score", 0.0)), 4),
                "semantic": round(float(item.get("semantic_score", 0.0)), 4),
                "graph": round(float(item.get("graph_score", 0.0)), 4),
                "property": round(p_score, 4),
            }
            results.append(item)

        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        top_results = results[: max(1, min(50, int(limit)))]

        return {
            "ok": True,
            "query": q,
            "count": len(top_results),
            "results": top_results,
            "model_id": self.embeddings.status()["active_model"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def build_rag_context(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        max_passages: int = 4,
        max_chars_per_passage: int = 650,
        min_score: float = 0.0,
        exclude_private_domains: bool = False,
    ) -> dict[str, Any]:
        """Recupera solo los fragmentos más relevantes y los encapsula como datos citados (anti-inyección)."""
        res = self.search(query, filters=filters, limit=max(max_passages * 2, max_passages))
        private_domains = {"cognitive-memory", "seraph-memory", "academic"}
        passages: list[dict[str, Any]] = []
        frames: list[str] = []
        for hit in res["results"]:
            if len(passages) >= max_passages:
                break
            if float(hit.get("hybrid_score") or 0.0) < float(min_score):
                continue
            if exclude_private_domains and str(hit.get("domain") or "").lower() in private_domains:
                continue
            raw_text = hit.get("matched_passage") or hit.get("snippet") or ""
            san = sanitize_retrieved_passage(
                raw_text,
                note_id=hit["note_id"],
                rel_path=hit["rel_path"],
                max_chars=max_chars_per_passage,
            )
            passages.append(
                {
                    **san,
                    "title": hit["title"],
                    "domain": hit["domain"],
                    "entity_type": hit["entity_type"],
                    "provenance": hit.get("provenance", ""),
                    "hybrid_score": hit["hybrid_score"],
                }
            )
            frames.append(san["data_only_frame"])
        return {
            "ok": True,
            "query": query,
            "has_documentary_support": len(passages) > 0,
            "passages": passages,
            "context_block": "\n\n".join(frames),
            "model_id": res["model_id"],
            "elapsed_ms": res["elapsed_ms"],
        }
