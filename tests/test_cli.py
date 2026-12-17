import json
import sys
from unittest.mock import Mock

import pytest

import main as cli


@pytest.mark.parametrize("args,full", [([], True), (["all", "--limit", "30"], False),
                                      (["upload"], False), (["all", "--dry-run"], True)])
def test_dispatch_and_report(args, full, tmp_path, monkeypatch):
    scrape = Mock(return_value={"saved": 1, "seen_ids": {"1"}, "full_scan": full, "limited": not full})
    upload = Mock(return_value={"removed": 1, "chunks_embedded": 0})
    monkeypatch.setattr(cli, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_scrape", scrape)
    monkeypatch.setattr(cli, "run_upload", upload)
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    cli.main()
    upload.assert_called_once_with(dry_run="--dry-run" in args, seen_ids={"1"} if full else None)
    if "--limit" in args:
        scrape.assert_called_once_with(limit=30)
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["status"] == "success" and latest["removed"] == 1
    assert latest == json.loads(next(tmp_path.glob("run-*.json")).read_text())


def test_failure_logged_before_nonzero_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_upload", Mock(return_value={"pending_cleanup": 1}))
    monkeypatch.setattr(sys, "argv", ["main.py", "upload"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1
    assert json.loads((tmp_path / "latest.json").read_text())["status"] == "partial_failure"


def test_incomplete_full_scrape_cancels_remote_writes(tmp_path, monkeypatch):
    scrape = Mock(return_value={"saved": 7, "full_scan": False, "limited": False})
    upload = Mock()
    monkeypatch.setattr(cli, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_scrape", scrape)
    monkeypatch.setattr(cli, "run_upload", upload)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(RuntimeError, match="Incomplete"):
        cli.main()
    upload.assert_not_called()
    assert json.loads((tmp_path / "latest.json").read_text())["status"] == "failed"
