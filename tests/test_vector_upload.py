"""Unit tests for delta uploads, upload-first update safety, orphan reconciliation, and retries."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import vector_upload.main as upload_mod
from google.genai import types


def _fake_client(existing_docs=(), upload_operations=(), poll_sequence=(), fail_delete_names=()):
    """Stub the Gemini calls used in one run and record their order."""
    events = []
    stores = Mock(spec=["list", "create", "get", "documents", "upload_to_file_search_store"])
    stores.list.return_value = []
    stores.create.return_value = SimpleNamespace(name="fileSearchStores/auto-created")
    stores.get.side_effect = lambda name: SimpleNamespace(
        name=name, display_name="Test store", active_documents_count=1, size_bytes=2048
    )
    stores.documents.list.return_value = list(existing_docs)

    def get(name):
        config = stores.upload_to_file_search_store.call_args.kwargs["config"]
        return types.Document(name=name, state="STATE_ACTIVE", custom_metadata=config["custom_metadata"])

    stores.documents.get.side_effect = get
    operations = iter(upload_operations)

    def upload(file_search_store_name, file, config):
        events.append(("upload", config["display_name"]))
        response = SimpleNamespace(document_name=f"{file_search_store_name}/documents/new-{len(events)}")
        return next(operations, SimpleNamespace(done=True, error=None, response=response))

    def delete(name, config=None):
        events.append(("delete", name))
        if name in fail_delete_names:
            raise RuntimeError(f"Delete failed for {name}")

    stores.upload_to_file_search_store.side_effect = upload
    stores.documents.delete.side_effect = delete
    polling = Mock(spec=["get"])
    polling.get.side_effect = poll_sequence
    return SimpleNamespace(file_search_stores=stores, operations=polling, events=events)


def _remote_doc(slug, document_id, checksum):
    return SimpleNamespace(
        display_name=slug, state="STATE_ACTIVE",
        name=f"fileSearchStores/test-store/documents/{document_id}",
        custom_metadata=[
            SimpleNamespace(key="source", string_value=upload_mod.SOURCE),
            SimpleNamespace(key="article_id", string_value=slug.split("-", 1)[0]),
            SimpleNamespace(key="checksum", string_value=checksum),
        ],
    )


class TestUploadMain:
    def _setup_env(self, tmp_path, monkeypatch, store_name="fileSearchStores/test-store",
                   api_key="test-key", use_generic_api_key=False):
        md_dir = tmp_path / "markdown"
        md_dir.mkdir(exist_ok=True)
        monkeypatch.setattr(upload_mod, "MD_DIR", md_dir)
        monkeypatch.setattr(upload_mod, "load_dotenv", Mock())
        monkeypatch.setenv("UPLOAD_WORKERS", "1")
        for name in ("GOOGLE_API_KEY", "API_KEY", "GEMINI_API_KEY", "GEMINI_FILE_SEARCH_STORE_NAME"):
            monkeypatch.delenv(name, raising=False)
        if api_key:
            monkeypatch.setenv("API_KEY" if use_generic_api_key else "GEMINI_API_KEY", api_key)
        if store_name:
            monkeypatch.setenv("GEMINI_FILE_SEARCH_STORE_NAME", store_name)
        monkeypatch.setattr(upload_mod.time, "sleep", lambda _: None)
        return md_dir

    def test_raises_value_error_when_api_key_missing(self, tmp_path, monkeypatch):
        self._setup_env(tmp_path, monkeypatch, api_key=None)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            upload_mod.main()

    def test_accepts_generic_api_key_and_auto_creates_store_when_store_name_missing(
        self, tmp_path, monkeypatch
    ):
        md_dir = self._setup_env(
            tmp_path, monkeypatch, store_name=None, api_key="from-docker-env", use_generic_api_key=True
        )
        (md_dir / "1-hello.md").write_text(
            "# Hello\n\nArticle URL: https://example.com/1\n\nContent\n", encoding="utf-8"
        )
        fake_client = _fake_client()
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: fake_client)

        summary = upload_mod.main()

        assert upload_mod.os.getenv("GEMINI_API_KEY") == "from-docker-env"
        fake_client.file_search_stores.create.assert_called_once()
        assert summary["added"] == 1
        assert summary["store_name"] == "fileSearchStores/auto-created"

    def test_raises_file_not_found_when_no_markdown_files(self, tmp_path, monkeypatch):
        self._setup_env(tmp_path, monkeypatch)
        with pytest.raises(FileNotFoundError, match="No markdown files found"):
            upload_mod.main()

    def test_upload_and_poll(self, tmp_path, monkeypatch):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        text = "Article URL: https://support.optisigns.com/hc/101\n\nGuide"
        checksum = hashlib.sha256(text.encode()).hexdigest()
        (md_dir / "101-guide.md").write_text(text)
        stamp = "2026-01-01"
        (tmp_path / "source.json").write_text(json.dumps({
            "101-guide": {"checksum": checksum, "updated_at": stamp}
        }))
        done = SimpleNamespace(done=True, error=None, response=SimpleNamespace(document_name="new"))
        client = _fake_client(upload_operations=[SimpleNamespace(done=False)], poll_sequence=[done])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        result = upload_mod.main()
        assert result["added"] == result["chunks_embedded"] == 1
        client.operations.get.assert_called_once()
        config = client.file_search_stores.upload_to_file_search_store.call_args.kwargs["config"]
        meta = {m["key"]: m for m in config["custom_metadata"]}
        assert meta["source"]["string_value"] == upload_mod.SOURCE
        assert meta["article_id"]["string_value"] == "101"
        assert meta["article_url"]["string_value"] == "https://support.optisigns.com/hc/101"
        assert meta["source_updated_at"]["string_value"] == stamp
        assert meta["checksum"]["string_value"] == checksum
        assert meta["estimated_chunks"]["numeric_value"] == 1

    @pytest.mark.parametrize("slug", ["2-old", "2-guide"])
    def test_update_verifies_before_cleanup(self, tmp_path, monkeypatch, slug):
        md = self._setup_env(tmp_path, monkeypatch)
        (md / "2-guide.md").write_text("New body")
        old = _remote_doc(slug, "old", "stale")
        client = _fake_client([old])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        assert upload_mod.main()["updated"] == 1
        assert client.events == [("upload", "2-guide"), ("delete", old.name)]

    @pytest.mark.parametrize("done", [True, False])
    def test_error_or_timeout_keeps_old(self, tmp_path, monkeypatch, done):
        md = self._setup_env(tmp_path, monkeypatch)
        (md / "2-guide.md").write_text("New body")
        monkeypatch.setenv("POLL_TIMEOUT_SECONDS", "0")
        op = SimpleNamespace(done=done, error="Quota exceeded")
        client = _fake_client([_remote_doc("2-guide", "old", "stale")], [op])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        assert upload_mod.main()["failed"] == 1
        client.file_search_stores.documents.delete.assert_not_called()

    def test_preview_without_store_never_creates_one(self, tmp_path, monkeypatch):
        md = self._setup_env(tmp_path, monkeypatch, store_name=None)
        (md / "1-guide.md").write_text("Guide")
        client = _fake_client()
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        plan = upload_mod.main(dry_run=True)
        assert plan["added"] == 1 and plan["files_embedded"] == 0
        client.file_search_stores.create.assert_not_called()
        assert not client.events

    @pytest.mark.parametrize("full,status,dry,fail,removed,retry", [
        (False, 404, False, False, 0, []),
        (True, 200, False, False, 0, []),
        (True, 429, False, False, 0, ["2"]),
        (True, 404, True, False, 1, []),
        (True, 404, False, False, 1, []),
        (True, 404, False, True, 0, ["2"]),
    ])
    def test_prune(self, tmp_path, monkeypatch, full, status, dry, fail, removed, retry):
        md = self._setup_env(tmp_path, monkeypatch)
        (md / "1-guide.md").write_text("Guide")
        old = _remote_doc("2-old", "old", "hash")
        url = "https://support.optisigns.com/hc/en-us/articles/2-old"
        old.custom_metadata.append(SimpleNamespace(key="article_url", string_value=url))
        client = _fake_client([old], fail_delete_names=[old.name] if fail else [])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        response = Mock(status_code=status)
        response.json.return_value = {"error": "RecordNotFound"}
        monkeypatch.setattr(upload_mod.requests, "get", Mock(return_value=response))
        result = upload_mod.main(seen_ids={"1"} if full else None, dry_run=dry)
        assert result["removed"] == removed and result["retry_article_ids"] == retry
        assert client.file_search_stores.documents.delete.called == (full and status == 404 and not dry)
        if dry:
            assert not client.events

    def test_reconciles_orphan_duplicate_remote_docs_and_retries_pending_delete(
        self, tmp_path, monkeypatch
    ):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        text = "# Stable\n\nArticle URL: https://example.com/9\n\nBody\n"
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        (md_dir / "9-stable.md").write_text(text, encoding="utf-8")

        existing_docs = [
            _remote_doc("9-stable", "doc-current", checksum),
            _remote_doc("9-stable", "doc-orphan", "old-hash"),
        ]

        fake_client = _fake_client(existing_docs=existing_docs)
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: fake_client)

        summary = upload_mod.main()

        assert summary["skipped"] == 1
        assert summary["added"] == 0
        assert [c.kwargs["name"] for c in fake_client.file_search_stores.documents.delete.call_args_list] == [
            "fileSearchStores/test-store/documents/doc-orphan"
        ]
        assert summary["pending_cleanup"] == 0

    def test_delete_failure_after_upload_records_pending_delete_without_losing_new_doc(
        self, tmp_path, monkeypatch
    ):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        (md_dir / "7-upd.md").write_text(
            "# Upd\n\nArticle URL: https://example.com/7\n\nNew content\n", encoding="utf-8"
        )
        existing_docs = [
            _remote_doc("7-upd", "doc7-old", "old-hash")
        ]

        fake_client = _fake_client(
            existing_docs=existing_docs,
            fail_delete_names={"fileSearchStores/test-store/documents/doc7-old"},
        )
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: fake_client)

        summary = upload_mod.main()

        assert summary["updated"] == 1
        assert summary["failed"] == 0
        assert summary["pending_cleanup"] == 1
        assert summary["retry_article_ids"] == ["7"]
        assert summary["status"] == "partial_failure"

        # Fresh runner, with the replacement already indexed and the obsolete copy still present.
        checksum = hashlib.sha256((md_dir / "7-upd.md").read_text().encode()).hexdigest()
        existing_docs.append(_remote_doc("7-upd", "current", checksum))
        retry = _fake_client(existing_docs)
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: retry)
        assert upload_mod.main()["status"] == "success"
        assert retry.events == [("delete", existing_docs[0].name)]

    def test_response_lost_after_upload_is_recovered_without_resubmission(self, tmp_path, monkeypatch):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        (md_dir / "8-guide.md").write_text("Guide")
        client = _fake_client()
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        upload = client.file_search_stores.upload_to_file_search_store
        upload.side_effect = TimeoutError()
        assert upload_mod.main()["failed"] == 1
        upload.assert_called_once()
        doc = _remote_doc("8-guide", "new", hashlib.sha256(b"Guide").hexdigest())
        client.file_search_stores.documents.list.return_value = [doc]
        assert upload_mod.main()["skipped"] == 1
        upload.assert_called_once()

    @pytest.mark.parametrize("state", ["STATE_PENDING", "STATE_UNSPECIFIED"])
    def test_unconfirmed_version_blocks_upload_and_cleanup(self, tmp_path, monkeypatch, state):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        (md_dir / "8-guide.md").write_text("Guide")
        old = _remote_doc("8-guide", "old", "old-hash")
        new = _remote_doc("8-guide", "new", hashlib.sha256(b"Guide").hexdigest())
        new.state = state
        client = _fake_client([old, new])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        assert upload_mod.main()["failed"] == 1
        assert not client.events

    def test_completed_operation_with_wrong_checksum_keeps_old_version(self, tmp_path, monkeypatch):
        md_dir = self._setup_env(tmp_path, monkeypatch)
        (md_dir / "8-guide.md").write_text("Guide")
        client = _fake_client([_remote_doc("8-guide", "old", "old-hash")])
        client.file_search_stores.documents.get.side_effect = None
        client.file_search_stores.documents.get.return_value = _remote_doc("8-guide", "new-1", "wrong")
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        assert upload_mod.main()["failed"] == 1
        client.file_search_stores.documents.delete.assert_not_called()

    def test_edit_then_resync_without_deleting_snapshot(self, tmp_path, monkeypatch):
        md = self._setup_env(tmp_path, monkeypatch)
        stamp = "2026-12-10T00:00:00Z"
        path = md / "1-guide.md"
        (md / "2-stale.md").write_text("Unrelated")
        # A legacy snapshot can contain a checksum from before the local edit.
        snapshot = {"1-guide": {"checksum": "old", "updated_at": stamp}}
        (tmp_path / "source.json").write_text(json.dumps(snapshot))
        client = _fake_client()
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        stores = client.file_search_stores
        current = "Original"
        for body, expected in [("Original", "skipped"), ("Edited", "updated"),
                               ("Edited", "skipped"), ("Original", "updated")]:
            path.write_text(body)
            doc = _remote_doc("1-guide", "current", hashlib.sha256(current.encode()).hexdigest())
            doc.custom_metadata.append(SimpleNamespace(key="source_updated_at", string_value=stamp))
            stores.documents.list.return_value = [doc]
            client.events.clear()
            result = upload_mod.main()
            assert result[expected] == 1 and result["added"] == result["failed"] == 0
            if expected == "updated":
                assert client.events == [("upload", "1-guide"), ("delete", doc.name)]
                meta = stores.upload_to_file_search_store.call_args.kwargs["config"]["custom_metadata"]
                assert next(m["string_value"] for m in meta if m["key"] == "checksum") == hashlib.sha256(body.encode()).hexdigest()
            else:
                assert not client.events
            current = body

    @pytest.mark.parametrize("stamp", ["2026-12-09T23:59:59Z", None])
    def test_old_or_undated_input_cannot_delete_newer_copy(self, tmp_path, monkeypatch, stamp):
        md = self._setup_env(tmp_path, monkeypatch)
        (md / "1-guide.md").write_text("Old")
        (tmp_path / "source.json").write_text(json.dumps({"1-guide": {"updated_at": stamp}}))
        old = _remote_doc("1-guide", "old", hashlib.sha256(b"Old").hexdigest())
        new = _remote_doc("1-guide", "new", "new-hash")
        new.custom_metadata.append(SimpleNamespace(key="source_updated_at", string_value="2026-12-10T07:00:00+07:00"))
        client = _fake_client([old, new])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        for preview in (True, False):
            result = upload_mod.main(dry_run=preview)
            assert result["skipped"] == 1 and result["files_embedded"] == 0
            assert not client.events

    @pytest.mark.parametrize("reason", ["wrong-origin", "pending", "ambiguous-404"])
    def test_prune_rejects_unconfirmed_deletions(self, monkeypatch, reason):
        doc = _remote_doc("2-old", "old", "hash")
        url = "https://support.optisigns.com/hc/en-us/articles/2"
        if reason == "wrong-origin":
            url = "https://example.org/2"
        if reason == "pending":
            doc.state = "STATE_PENDING"
        doc.custom_metadata.append(SimpleNamespace(key="article_url", string_value=url))
        response = Mock(status_code=404)
        response.json.return_value = {"error": "Other" if reason == "ambiguous-404" else "RecordNotFound"}
        monkeypatch.setattr(upload_mod.requests, "get", Mock(return_value=response))
        client = _fake_client([doc])
        removed, retry = upload_mod.prune_missing(client, {"2": [doc]}, {"1"}, False)
        assert removed == 0 and not client.events
        assert retry == ([] if reason == "wrong-origin" else ["2"])

    def test_cleanup_respects_source_and_recognizes_legacy(self, tmp_path, monkeypatch):
        md = self._setup_env(tmp_path, monkeypatch)
        (md / "2-guide.md").write_text("Guide")
        current = _remote_doc("2-guide", "current", hashlib.sha256(b"Guide").hexdigest())
        foreign = _remote_doc("2-guide", "foreign", "old")
        foreign.custom_metadata[0].string_value = "other"
        unknown = _remote_doc("2-guide", "unknown", "old")
        for doc in (current, unknown):
            doc.custom_metadata.pop(0)
        url = "https://support.optisigns.com/hc/en-us/articles/2-guide"
        for doc in (current, foreign):
            doc.custom_metadata.append(SimpleNamespace(key="article_url", string_value=url))
        client = _fake_client([current, foreign, unknown])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        assert upload_mod.main()["skipped"] == 1
        assert not client.events

    @pytest.mark.parametrize("detail,remove", [
        ({"id": 2, "draft": True}, True),
        ({"id": 2, "body": "<p><br></p>"}, True),
        ({"id": 2, "body": "<img src='a'>"}, False),
        ({"id": 2, "body": "Live"}, False),
        ({"id": 2, "body": None}, False),
        ({"id": 3, "draft": True}, False),
    ])
    def test_full_scan_rechecks_unsaved_article(self, tmp_path, monkeypatch, detail, remove):
        import scrape.main as scrape
        md = self._setup_env(tmp_path, monkeypatch)
        monkeypatch.setattr(scrape, "MD_DIR", md)
        monkeypatch.setattr(scrape, "RAW_DIR", tmp_path / "raw")
        monkeypatch.delenv("MAX_ARTICLES", raising=False)
        page = {"articles": [{"id": 2, "draft": detail.get("draft", False), "body": ""}],
                "next_page": None, "count": 1}
        monkeypatch.setattr(scrape, "fetch_page", Mock(return_value=page))
        result = scrape.main()
        assert result["full_scan"] and result["saved"] == 0
        doc = _remote_doc("2-old", "old", "hash")
        url = "https://support.optisigns.com/hc/en-us/articles/2-old"
        doc.custom_metadata.append(SimpleNamespace(key="article_url", string_value=url))
        client = _fake_client([doc])
        monkeypatch.setattr(upload_mod.genai, "Client", lambda: client)
        response = Mock(status_code=200)
        response.json.return_value = {"article": detail}
        monkeypatch.setattr(upload_mod.requests, "get", Mock(return_value=response))
        summary = upload_mod.main(seen_ids=result["seen_ids"])
        assert summary["removed"] == int(remove)
        assert summary["retry_article_ids"] == ([] if remove else ["2"])
        assert client.events == ([("delete", doc.name)] if remove else [])


def test_delta_keeps_one_matching_version_regardless_of_api_order():
    docs = [_remote_doc("2-guide", key, "current") for key in ("b", "a")]
    docs.append(_remote_doc("2-guide", "c", "old"))
    plan = upload_mod.plan_delta(docs, "current")
    assert plan.action == "skipped"
    assert plan.delete_after_success == (docs[0].name, docs[2].name)
    assert upload_mod.plan_delta(docs[::-1], "current") == plan
