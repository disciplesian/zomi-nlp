"""Ensure restricted source artifacts cannot enter a public Hub destination."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from zomi_nlp.push_to_hub import push


def test_public_upload_rejected():
    with pytest.raises(SystemExit, match="Public upload disabled"):
        push("owner/dataset", None, None, private=False, token="synthetic")


def test_existing_public_destination_rejected(monkeypatch):
    api = MagicMock()
    api.repo_info.return_value = SimpleNamespace(private=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda **_: api))
    with pytest.raises(SystemExit, match="Destination not explicitly private"):
        push("owner/dataset", None, None, token="synthetic")
    api.upload_file.assert_not_called()
    api.upload_folder.assert_not_called()
