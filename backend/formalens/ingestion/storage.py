"""Filesystem document store, scoped per workspace. Every path goes through ``safe_join``."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from formalens.core.errors import NotFound
from formalens.schemas.document import DocumentRecord
from formalens.security.files import check_safe_id, safe_join


class DocumentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def workspace_dir(self, workspace_id: str) -> Path:
        return safe_join(self.root, "workspaces", check_safe_id(workspace_id))

    def document_dir(self, workspace_id: str, document_id: str) -> Path:
        return safe_join(self.workspace_dir(workspace_id), "documents", check_safe_id(document_id))

    # --- dedup index (sha256 -> document_id), per workspace so workspaces never see each other's files
    def _hash_index_path(self, workspace_id: str) -> Path:
        return self.workspace_dir(workspace_id) / "hash_index.json"

    def _read_hash_index(self, workspace_id: str) -> dict[str, str]:
        p = self._hash_index_path(workspace_id)
        return json.loads(p.read_text("utf-8")) if p.exists() else {}

    def find_by_hash(self, workspace_id: str, sha256: str) -> str | None:
        doc_id = self._read_hash_index(workspace_id).get(sha256)
        if doc_id and (self.document_dir(workspace_id, doc_id) / "manifest.json").exists():
            return doc_id
        return None

    def register_hash(self, workspace_id: str, sha256: str, document_id: str) -> None:
        idx = self._read_hash_index(workspace_id)
        idx[sha256] = document_id
        _atomic_write(self._hash_index_path(workspace_id), json.dumps(idx, indent=1))

    # --- records
    def save_manifest(self, record: DocumentRecord) -> None:
        d = self.document_dir(record.workspace_id, record.document_id)
        _atomic_write(d / "manifest.json", record.model_dump_json(indent=1))

    def load_manifest(self, workspace_id: str, document_id: str) -> DocumentRecord:
        p = self.document_dir(workspace_id, document_id) / "manifest.json"
        if not p.exists():
            raise NotFound(f"document {document_id} not found")
        return DocumentRecord.model_validate_json(p.read_text("utf-8"))

    def list_documents(self, workspace_id: str) -> list[DocumentRecord]:
        base = self.workspace_dir(workspace_id) / "documents"
        if not base.exists():
            return []
        return [
            DocumentRecord.model_validate_json((d / "manifest.json").read_text("utf-8"))
            for d in sorted(base.iterdir())
            if (d / "manifest.json").exists()
        ]

    def delete_document(self, workspace_id: str, document_id: str) -> None:
        """Remove original, page images, text and manifest, and the dedup entry."""
        rec = self.load_manifest(workspace_id, document_id)
        shutil.rmtree(self.document_dir(workspace_id, document_id))
        idx = self._read_hash_index(workspace_id)
        if idx.get(rec.sha256) == document_id:
            del idx[rec.sha256]
            _atomic_write(self._hash_index_path(workspace_id), json.dumps(idx, indent=1))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
