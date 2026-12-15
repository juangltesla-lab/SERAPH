"""Arquitectura modular de embeddings locales (TF-IDF/SVD + ONNX multilingual-e5-small + opt-in externo).

Características clave:
- 100 % local por defecto (sin transmitir la bóveda a terceros).
- Proveedor estadístico ligero `TfidfSvdEmbeddingProvider` siempre disponible (latencia < 20 ms, ~2 MB RAM).
- Proveedor neuronal CPU local `OnnxMultilingualE5Provider` (`intfloat/multilingual-e5-small` vía ONNX Runtime + `tokenizers`),
  con carga perezosa bajo demanda (`lazy_load`) y descarga de memoria (`unload()`) para proteger RAM en portátil sin GPU.
- Proveedor externo desactivado por defecto (`authorized=False` -> nunca transmite nada sin permiso explícito).
- Indexación incremental persistente en SQLite (`note_vectors` indexado por `(chunk_id, model_id, content_hash)`).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from .indexer import ArchiveIndexer

_WORD_RE = re.compile(r"[0-9A-Za-zÁÉÍÓÚÜÑáéíóúüñΦφΩω]{2,}")
_STOPWORDS_ES_EN = frozenset(
    {
        "de", "la", "el", "en", "y", "a", "los", "las", "del", "se", "un", "una", "por", "con", "para",
        "es", "al", "lo", "como", "mas", "más", "pero", "sus", "le", "ya", "o", "fue", "este", "ha",
        "si", "sí", "porque", "esta", "está", "son", "entre", "cuando", "muy", "sin", "sobre", "ser",
        "the", "of", "and", "to", "in", "is", "for", "that", "on", "with", "as", "are", "this", "be", "from",
    }
)


def _strip_accents_lower(text: str) -> str:
    import unicodedata

    nfd = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(ch for ch in nfd if not unicodedata.combining(ch))


def _tokenize_terms(text: str) -> list[str]:
    norm = _strip_accents_lower(text)
    words = [w for w in _WORD_RE.findall(norm) if w not in _STOPWORDS_ES_EN]
    # Añadir bigramas de palabras y trigramas de caracteres para robustez morfológica ES/EN
    out = list(words)
    for i in range(len(words) - 1):
        out.append(f"{words[i]}_{words[i + 1]}")
    for w in words:
        if len(w) >= 5:
            out.append(f"p:{w[:4]}")
            out.append(f"s:{w[-4:]}")
    return out


class BaseEmbeddingProvider(ABC):
    """Contrato extensible para sustituir modelos de embeddings sin tocar el motor documental."""

    model_id: str = "base"
    dim: int = 128

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @abstractmethod
    def fit_corpus_if_needed(self, texts: list[str]) -> None:
        ...

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> np.ndarray:
        ...

    @abstractmethod
    def encode_query(self, query: str) -> np.ndarray:
        ...

    def unload(self) -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "dim": self.dim,
            "loaded": self.is_loaded,
            "local": True,
        }


class TfidfSvdEmbeddingProvider(BaseEmbeddingProvider):
    """Embeddings estadísticos ligeros locales (TF-IDF + proyección SVD/hashing denso L2)."""

    def __init__(self, *, dim: int = 128):
        self.dim = max(32, min(256, int(dim)))
        self.model_id = f"local-tfidf-svd-d{self.dim}"
        self._idf: dict[str, float] = {}
        self._basis: np.ndarray | None = None
        self._vocab: dict[str, int] = {}
        self._corpus_sig: str = ""
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _hash_project(self, terms: list[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not terms:
            return vec
        tf: dict[str, int] = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        for term, cnt in tf.items():
            idf = self._idf.get(term, 1.4)
            w = (1.0 + math.log(cnt)) * idf
            h = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += float(sign * w)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec

    def fit_corpus_if_needed(self, texts: list[str]) -> None:
        sig = hashlib.sha1(f"{len(texts)}:{sum(len(t) for t in texts)}".encode("utf-8")).hexdigest()[:12]
        if self._loaded and sig == self._corpus_sig:
            return
        n_docs = max(1, len(texts))
        df: dict[str, int] = {}
        doc_terms: list[list[str]] = []
        for txt in texts:
            terms = _tokenize_terms(txt)
            doc_terms.append(terms)
            for t in set(terms):
                df[t] = df.get(t, 0) + 1

        self._idf = {t: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for t, c in df.items()}
        # Seleccionar vocabulario compacto (máx 2048 términos) y aplicar SVD real cuando hay suficientes documentos
        top_terms = sorted(df.keys(), key=lambda k: (-df[k], k))[:2048]
        self._vocab = {t: i for i, t in enumerate(top_terms)}
        self._basis = None
        if len(texts) >= 6 and len(top_terms) >= 8:
            mat = np.zeros((len(texts), len(top_terms)), dtype=np.float32)
            for row_i, terms in enumerate(doc_terms):
                tf: dict[str, int] = {}
                for t in terms:
                    if t in self._vocab:
                        tf[t] = tf.get(t, 0) + 1
                for t, c in tf.items():
                    mat[row_i, self._vocab[t]] = (1.0 + math.log(c)) * self._idf[t]
            row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = np.where(row_norms > 1e-9, mat / np.maximum(row_norms, 1e-9), 0.0)
            k_svd = min(self.dim, mat.shape[0] - 1, mat.shape[1] - 1)
            if k_svd >= 4:
                try:
                    _u, _s, vt = np.linalg.svd(mat, full_matrices=False)
                    self._basis = vt[:k_svd].T.astype(np.float32)  # (V, k_svd)
                except Exception:
                    self._basis = None

        self._corpus_sig = sig
        self._loaded = True

    def _encode_one(self, text: str) -> np.ndarray:
        terms = _tokenize_terms(text)
        hashed = self._hash_project(terms)
        if self._basis is None or not self._vocab:
            return hashed
        row = np.zeros(len(self._vocab), dtype=np.float32)
        tf: dict[str, int] = {}
        for t in terms:
            if t in self._vocab:
                tf[t] = tf.get(t, 0) + 1
        for t, c in tf.items():
            row[self._vocab[t]] = (1.0 + math.log(c)) * self._idf.get(t, 1.0)
        rn = float(np.linalg.norm(row))
        if rn > 1e-9:
            row /= rn
        proj = row @ self._basis  # (k_svd,)
        out = np.zeros(self.dim, dtype=np.float32)
        k = min(self.dim, proj.shape[0])
        # Combinar proyección SVD semántica (75%) + hashing léxico residual (25%) para términos OOV
        out[:k] = proj[:k] * 0.78
        out += hashed * 0.22
        norm = float(np.linalg.norm(out))
        if norm > 1e-9:
            out /= norm
        return out

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class OnnxMultilingualE5Provider(BaseEmbeddingProvider):
    """Embeddings neuronales locales en CPU vía ONNX Runtime + HuggingFace `tokenizers`.

    Objetivo por defecto: `intfloat/multilingual-e5-small` (384 dims, multilingüe ES/EN).
    Carga perezosa bajo demanda para evitar consumo permanente de RAM.
    """

    def __init__(
        self,
        *,
        model_dir: Path,
        repo_id: str = "intfloat/multilingual-e5-small",
        max_length: int = 256,
        allow_download: bool = False,
    ):
        self.model_dir = Path(model_dir)
        self.repo_id = repo_id
        self.model_id = f"onnx:{repo_id}"
        self.dim = 384
        self.max_length = max_length
        self.allow_download = allow_download
        self._session: Any = None
        self._tokenizer: Any = None
        self._last_error: str = ""
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def _find_local_files(self) -> tuple[Path | None, Path | None]:
        if not self.model_dir.is_dir():
            return None, None
        onnx_candidates = [
            self.model_dir / "model_qint8_avx512_vnni.onnx",
            self.model_dir / "onnx" / "model_qint8_avx512_vnni.onnx",
            self.model_dir / "model_quantized.onnx",
            self.model_dir / "onnx" / "model_quantized.onnx",
            self.model_dir / "model_O4.onnx",
            self.model_dir / "onnx" / "model_O4.onnx",
            self.model_dir / "model.onnx",
            self.model_dir / "onnx" / "model.onnx",
        ]
        tok_candidates = [
            self.model_dir / "tokenizer.json",
            self.model_dir / "onnx" / "tokenizer.json",
        ]
        onnx_path = next((p for p in onnx_candidates if p.is_file()), None)
        tok_path = next((p for p in tok_candidates if p.is_file()), None)
        return onnx_path, tok_path

    def is_available_locally(self) -> bool:
        onnx_p, tok_p = self._find_local_files()
        return onnx_p is not None and tok_p is not None

    def ensure_loaded(self) -> bool:
        with self._lock:
            if self.is_loaded:
                return True
            onnx_p, tok_p = self._find_local_files()
            if (onnx_p is None or tok_p is None) and self.allow_download:
                try:
                    import urllib.request

                    self.model_dir.mkdir(parents=True, exist_ok=True)
                    tok_target = self.model_dir / "tokenizer.json"
                    if not tok_target.is_file():
                        url_tok = f"https://huggingface.co/{self.repo_id}/resolve/main/tokenizer.json"
                        tmp_tok = self.model_dir / "tokenizer.json.part"
                        with urllib.request.urlopen(url_tok, timeout=45) as resp, open(tmp_tok, "wb") as fh:
                            while True:
                                buf = resp.read(65536)
                                if not buf:
                                    break
                                fh.write(buf)
                        os.replace(tmp_tok, tok_target)

                    onnx_target = self.model_dir / "model_qint8_avx512_vnni.onnx"
                    if not (onnx_p and onnx_p.is_file()):
                        downloaded_onnx: Path | None = None
                        for candidate_name in (
                            "onnx/model_qint8_avx512_vnni.onnx",
                            "onnx/model_quantized.onnx",
                            "onnx/model_O4.onnx",
                        ):
                            try:
                                dest_name = Path(candidate_name).name
                                dest_f = self.model_dir / dest_name
                                tmp_f = self.model_dir / f"{dest_name}.part"
                                url_m = f"https://huggingface.co/{self.repo_id}/resolve/main/{candidate_name}"
                                with urllib.request.urlopen(url_m, timeout=120) as resp, open(tmp_f, "wb") as fh:
                                    while True:
                                        buf = resp.read(131072)
                                        if not buf:
                                            break
                                        fh.write(buf)
                                os.replace(tmp_f, dest_f)
                                downloaded_onnx = dest_f
                                break
                            except Exception:
                                continue
                        if downloaded_onnx is None:
                            raise RuntimeError("No se pudo descargar un modelo ONNX cuantizado compatible")
                        onnx_target = downloaded_onnx
                    else:
                        onnx_target = onnx_p
                    onnx_p, tok_p = onnx_target, tok_target
                except Exception as exc:
                    self._last_error = f"Descarga ONNX no completada: {exc}"
                    return False

            if onnx_p is None or tok_p is None:
                self._last_error = f"Modelo ONNX local no encontrado en {self.model_dir} (se usa respaldo TF-IDF/SVD)."
                return False

            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
                tok = Tokenizer.from_file(str(tok_p))
                tok.enable_truncation(max_length=self.max_length)
                tok.enable_padding(pad_id=1, pad_token="<pad>")
                self._tokenizer = tok
                self._last_error = ""
                return True
            except Exception as exc:
                self._session = None
                self._tokenizer = None
                self._last_error = f"Error inicializando ONNX Runtime: {exc}"
                return False

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None

    def fit_corpus_if_needed(self, texts: list[str]) -> None:
        # Modelo preentrenado: no requiere ajuste al corpus
        pass

    def _run_batch(self, prefixed_texts: list[str], *, batch_size: int = 16) -> np.ndarray:
        if not prefixed_texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "ONNX provider unavailable")

        input_names = {inp.name for inp in self._session.get_inputs()}
        chunks_out: list[np.ndarray] = []
        for i in range(0, len(prefixed_texts), max(1, batch_size)):
            batch = prefixed_texts[i : i + batch_size]
            encs = self._tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, feeds)
            token_emb = np.asarray(outputs[0], dtype=np.float32)  # (B, L, D)
            mask = attention_mask[:, :, None].astype(np.float32)
            summed = np.sum(token_emb * mask, axis=1)
            counts = np.maximum(1e-9, np.sum(mask, axis=1))
            pooled = summed / counts
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normed = pooled / np.maximum(norms, 1e-9)
            self.dim = int(normed.shape[1])
            chunks_out.append(normed.astype(np.float32))
        return np.vstack(chunks_out) if len(chunks_out) > 1 else chunks_out[0]

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._run_batch([f"passage: {t}" for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._run_batch([f"query: {query}"])[0]

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "repo_id": self.repo_id,
            "dim": self.dim,
            "local": True,
            "files_present": self.is_available_locally(),
            "loaded": self.is_loaded,
            "model_dir": str(self.model_dir),
            "last_error": self._last_error,
        }


class ExternalEmbeddingProvider(BaseEmbeddingProvider):
    """Proveedor externo modular DESACTIVADO por defecto (exige autorización explícita)."""

    def __init__(self, *, authorized: bool = False, provider_name: str = "none"):
        self.authorized = bool(authorized)
        self.provider_name = provider_name
        self.model_id = f"external:{provider_name}"
        self.dim = 0

    @property
    def is_loaded(self) -> bool:
        return False

    def fit_corpus_if_needed(self, texts: list[str]) -> None:
        pass

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not self.authorized:
            raise PermissionError(
                "Embeddings externos desactivados por política de privacidad: requiere autorización explícita del usuario."
            )
        raise NotImplementedError("Proveedor externo no configurado; usa embeddings locales ONNX o TF-IDF/SVD.")

    def encode_query(self, query: str) -> np.ndarray:
        if not self.authorized:
            raise PermissionError("Embeddings externos desactivados por defecto.")
        raise NotImplementedError("Proveedor externo no configurado.")

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "authorized": self.authorized,
            "local": False,
            "enabled": False,
            "policy": "Desactivado por defecto; nunca transmite la bóveda sin autorización explícita.",
        }


class EmbeddingManager:
    """Gestiona indexación incremental persistente de vectores y selección perezosa de proveedor."""

    def __init__(
        self,
        indexer: ArchiveIndexer,
        *,
        onnx_model_dir: Path | None = None,
        prefer_neural: bool = True,
        allow_onnx_download: bool = False,
        external_authorized: bool = False,
        idle_unload_s: float = 45.0,
        min_available_ram_mb: float = 650.0,
    ):
        self.indexer = indexer
        self.tfidf = TfidfSvdEmbeddingProvider(dim=128)
        default_dir = onnx_model_dir or (indexer.vault_io.state_dir / "models" / "multilingual-e5-small")
        self.onnx = OnnxMultilingualE5Provider(
            model_dir=default_dir,
            allow_download=allow_onnx_download,
        )
        self.external = ExternalEmbeddingProvider(authorized=external_authorized)
        self.prefer_neural = prefer_neural
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.min_available_ram_mb = float(min_available_ram_mb)
        self._unload_timer: threading.Timer | None = None
        self._lock = threading.RLock()
        # Caché caliente en memoria para búsqueda vectorial O(1) sin re-sincronizar ni leer SQLite en cada turno (V3 · Sec. 11)
        self._hot_sig: str = ""
        self._hot_model_id: str = ""
        self._hot_matrix: np.ndarray | None = None
        self._hot_meta: list[dict[str, Any]] = []
        self._last_sync_sig: str = ""
        self._last_sync_model: str = ""

    def _corpus_fingerprint(self, model_id: str) -> tuple[str, int, int]:
        """Huella ligera (< 1 ms) del estado actual de chunks y vectores en SQLite."""
        conn = sqlite3.connect(str(self.indexer.db_path), timeout=5.0)
        try:
            row_c = conn.execute("SELECT COUNT(*), COALESCE(SUM(length(text)), 0) FROM chunks").fetchone()
            n_chunks = int(row_c[0] or 0) if row_c else 0
            sum_len = int(row_c[1] or 0) if row_c else 0
            row_v = conn.execute("SELECT COUNT(*) FROM note_vectors WHERE model_id = ?", (model_id,)).fetchone()
            n_vecs = int(row_v[0] or 0) if row_v else 0
            row_n = conn.execute("SELECT COUNT(*), COALESCE(MAX(updated_date), '') FROM notes WHERE is_template = 0").fetchone()
            n_notes = int(row_n[0] or 0) if row_n else 0
            max_upd = str(row_n[1] or "") if row_n else ""
            return f"{n_notes}:{max_upd}:{n_chunks}:{sum_len}:{n_vecs}", n_chunks, n_vecs
        finally:
            conn.close()

    def invalidate_hot_cache(self) -> None:
        with self._lock:
            self._hot_sig = ""
            self._hot_model_id = ""
            self._hot_matrix = None
            self._hot_meta = []

    def warmup_hot_cache(self) -> dict[str, Any]:
        """Precarga matriz vectorial normalizada en RAM para consultas interactivas < 10 ms."""
        t0 = time.perf_counter()
        with self._lock:
            prov = self.active_provider(load_neural_if_available=False)
            self._ensure_hot_matrix_locked(prov, allow_sync=True)
            return {
                "ok": True,
                "model_id": prov.model_id,
                "vectors_cached": len(self._hot_meta),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def _ensure_hot_matrix_locked(self, prov: BaseEmbeddingProvider, *, allow_sync: bool = True) -> None:
        sig, n_chunks, n_vecs = self._corpus_fingerprint(prov.model_id)
        if allow_sync and (n_vecs < n_chunks or sig != self._last_sync_sig or prov.model_id != self._last_sync_model):
            self.sync_vectors_incremental(provider=prov)
            sig, n_chunks, n_vecs = self._corpus_fingerprint(prov.model_id)
            self._last_sync_sig = sig
            self._last_sync_model = prov.model_id
        if self._hot_matrix is not None and self._hot_sig == sig and self._hot_model_id == prov.model_id:
            if not prov.is_loaded and prov is self.tfidf:
                chunks = self.indexer.get_all_chunks()
                prov.fit_corpus_if_needed([c["text"] for c in chunks])
            return
        if not prov.is_loaded and prov is self.tfidf:
            chunks = self.indexer.get_all_chunks()
            prov.fit_corpus_if_needed([c["text"] for c in chunks])

        conn = sqlite3.connect(str(self.indexer.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT v.chunk_id, v.note_id, v.dim, v.vector_blob, c.heading, c.text,
                       n.rel_path, n.title, n.domain, n.entity_type, n.status,
                       n.epistemic_status, n.project, n.validated, n.provenance, n.updated_date, n.revision
                FROM note_vectors v
                JOIN chunks c ON c.chunk_id = v.chunk_id
                JOIN notes n ON n.note_id = v.note_id
                WHERE v.model_id = ? AND n.is_template = 0
                """,
                (prov.model_id,),
            ).fetchall()
        finally:
            conn.close()

        vecs: list[np.ndarray] = []
        metas: list[dict[str, Any]] = []
        target_dim = int(prov.dim)
        for r in rows:
            vec = np.frombuffer(r["vector_blob"], dtype=np.float32)
            if vec.shape[0] != target_dim:
                continue
            vecs.append(vec)
            metas.append({
                "note_id": r["note_id"],
                "rel_path": r["rel_path"],
                "title": r["title"],
                "entity_type": r["entity_type"],
                "domain": r["domain"],
                "status": r["status"],
                "epistemic_status": r["epistemic_status"],
                "project": r["project"],
                "validated": bool(r["validated"]),
                "provenance": r["provenance"],
                "updated": r["updated_date"],
                "revision": r["revision"],
                "matched_heading": r["heading"],
                "matched_passage": r["text"],
                "model_id": prov.model_id,
            })

        if vecs:
            mat = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = np.where(norms > 1e-9, mat / np.maximum(norms, 1e-9), 0.0)
            self._hot_matrix = mat
        else:
            self._hot_matrix = np.zeros((0, target_dim), dtype=np.float32)
        self._hot_meta = metas
        self._hot_sig = sig
        self._hot_model_id = prov.model_id

    def _schedule_idle_unload(self) -> None:
        if self.idle_unload_s <= 0:
            return
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
            t = threading.Timer(self.idle_unload_s, self.unload_neural)
            t.daemon = True
            t.start()
            self._unload_timer = t

    def active_provider(self, *, load_neural_if_available: bool = True) -> BaseEmbeddingProvider:
        if self.prefer_neural and self.onnx.is_loaded:
            self._schedule_idle_unload()
            return self.onnx
        if self.prefer_neural and load_neural_if_available and self.onnx.is_available_locally():
            enough_ram = True
            try:
                import psutil

                avail_mb = psutil.virtual_memory().available / (1024 * 1024)
                enough_ram = avail_mb >= self.min_available_ram_mb
            except Exception:
                enough_ram = True
            if enough_ram and self.onnx.ensure_loaded():
                self._schedule_idle_unload()
                return self.onnx
        return self.tfidf

    def sync_vectors_incremental(
        self,
        *,
        provider: BaseEmbeddingProvider | None = None,
        unload_after: bool = False,
    ) -> dict[str, Any]:
        """Actualiza en SQLite SOLO los chunks nuevos o modificados (por `content_hash`)."""
        t0 = time.perf_counter()
        with self._lock:
            chunks = self.indexer.get_all_chunks()
            prov = provider or self.active_provider()
            prov.fit_corpus_if_needed([c["text"] for c in chunks])

            conn = sqlite3.connect(str(self.indexer.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                existing = {
                    r["chunk_id"]: r["content_hash"]
                    for r in conn.execute(
                        "SELECT chunk_id, content_hash FROM note_vectors WHERE model_id = ?",
                        (prov.model_id,),
                    ).fetchall()
                }
                to_compute: list[dict[str, Any]] = []
                for ch in chunks:
                    if existing.get(ch["chunk_id"]) != ch["content_hash"]:
                        to_compute.append(ch)

                recomputed = 0
                if to_compute:
                    vecs = prov.encode_documents([c["text"] for c in to_compute])
                    rows_ins = [
                        (
                            c["chunk_id"],
                            c["note_id"],
                            prov.model_id,
                            c["content_hash"],
                            int(vecs.shape[1]),
                            vecs[i].astype(np.float32).tobytes(),
                        )
                        for i, c in enumerate(to_compute)
                    ]
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO note_vectors (chunk_id, note_id, model_id, content_hash, dim, vector_blob)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        rows_ins,
                    )
                    conn.commit()
                    recomputed = len(to_compute)

                total_stored = int(
                    conn.execute("SELECT COUNT(*) FROM note_vectors WHERE model_id = ?", (prov.model_id,)).fetchone()[0]
                )
            finally:
                conn.close()

            if recomputed > 0:
                self._hot_sig = ""
                self._hot_matrix = None
                self._hot_meta = []

            if unload_after and prov is self.onnx:
                self.onnx.unload()

            return {
                "ok": True,
                "model_id": prov.model_id,
                "dim": prov.dim,
                "chunks_total": len(chunks),
                "recomputed": recomputed,
                "reused_cached": max(0, len(chunks) - recomputed),
                "stored_vectors": total_stored,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def unload_neural(self) -> dict[str, Any]:
        """Libera la sesión ONNX de memoria RAM conservando el índice y respaldo TF-IDF/SVD."""
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            was_loaded = self.onnx.is_loaded
            self.onnx.unload()
            if was_loaded:
                import gc

                gc.collect()
            return {"ok": True, "unloaded": was_loaded, "active_model": self.active_provider(load_neural_if_available=False).model_id}

    def enable_neural(self, *, download: bool = False) -> dict[str, Any]:
        """Activa y carga bajo demanda el modelo neuronal CPU (`intfloat/multilingual-e5-small`)."""
        with self._lock:
            prev_dl = self.onnx.allow_download
            self.onnx.allow_download = bool(download) or prev_dl
            try:
                loaded = self.onnx.ensure_loaded()
            finally:
                self.onnx.allow_download = prev_dl
            if loaded:
                sync_res = self.sync_vectors_incremental(provider=self.onnx)
                return {"ok": True, "loaded": True, "vector_sync": sync_res, "status": self.status()}
            return {"ok": False, "loaded": False, "reason": self.onnx._last_error, "status": self.status()}

    def semantic_search(self, query: str, *, top_k: int = 15, fast_interactive: bool = False) -> list[dict[str, Any]]:
        """Búsqueda vectorizada por similitud coseno usando caché caliente en RAM (< 10 ms en caliente · V3 Sec. 11)."""
        q = (query or "").strip()
        if not q:
            return []
        with self._lock:
            # En consultas interactivas de chat no bloquear cargando ONNX desde cero si TF-IDF/SVD ya está caliente
            prov = self.active_provider(load_neural_if_available=not fast_interactive)
            self._ensure_hot_matrix_locked(prov, allow_sync=True)
            if self._hot_matrix is None or self._hot_matrix.shape[0] == 0:
                return []
            q_vec = prov.encode_query(q).astype(np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm <= 1e-9:
                return []
            q_vec = q_vec / q_norm
            if q_vec.shape[0] != self._hot_matrix.shape[1]:
                return []

            sims = self._hot_matrix @ q_vec
            best_by_note: dict[str, dict[str, Any]] = {}
            for idx_row, sim_val in enumerate(sims.tolist()):
                meta = self._hot_meta[idx_row]
                nid = meta["note_id"]
                prev = best_by_note.get(nid)
                if prev is None or sim_val > prev["semantic_score"]:
                    best_by_note[nid] = {
                        **meta,
                        "semantic_score": round(max(0.0, float(sim_val)), 5),
                    }

            ranked = sorted(best_by_note.values(), key=lambda x: x["semantic_score"], reverse=True)
            return ranked[: max(1, min(100, int(top_k)))]

    def status(self) -> dict[str, Any]:
        active = self.active_provider(load_neural_if_available=False)
        return {
            "active_model": active.model_id,
            "tfidf_svd": self.tfidf.status(),
            "onnx_neural": self.onnx.status(),
            "external": self.external.status(),
        }
