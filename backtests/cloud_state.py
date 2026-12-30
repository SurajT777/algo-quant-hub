"""Permanent State Persistence across Local Disk, Streamlit Secrets, and GitHub API.

Solves Streamlit Community Cloud's ephemeral filesystem limitation:
- Reads runtime secrets safely from `os.environ`, `.env`, or `st.secrets`.
- Writes files locally immediately and, when `GITHUB_TOKEN` is configured,
  commits updated JSON/CSV state directly to `SurajT777/algo-quant-hub` (`main`)
  so Money allocations, Paper Option trades, and SL exits survive container restarts.
"""

import base64
import json
import os
from pathlib import Path
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
DEFAULT_REPO = "SurajT777/algo-quant-hub"
DEFAULT_BRANCH = "main"


def get_runtime_secrets() -> dict[str, str]:
    """Merge `os.environ`, local `.env`, and Streamlit `st.secrets` cleanly."""
    merged = {str(k): str(v) for k, v in os.environ.items() if v is not None}

    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            merged.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    try:
        import streamlit as st  # noqa: WPS433

        if hasattr(st, "secrets"):
            for k in list(st.secrets.keys()):
                val = st.secrets[k]
                if isinstance(val, (str, int, float, bool)):
                    merged.setdefault(str(k), str(val))
    except Exception:
        pass

    return merged


def is_github_sync_configured() -> bool:
    sec = get_runtime_secrets()
    tok = (sec.get("GITHUB_TOKEN") or sec.get("GH_SYNC_TOKEN") or "").strip()
    return bool(tok)


def save_repo_file(rel_path: str, content_str: str, commit_message: str) -> dict:
    """Persist file locally and push via GitHub Contents API when token is available."""
    rel_clean = rel_path.replace("\\", "/").lstrip("/")
    target = ROOT / rel_clean
    target.parent.mkdir(parents=True, exist_ok=True)
    local_ok = False
    try:
        target.write_text(content_str, encoding="utf-8")
        local_ok = True
    except Exception as exc:
        return {"local_ok": False, "cloud_synced": False, "status": f"LOCAL_WRITE_ERROR: {exc}"}

    sec = get_runtime_secrets()
    token = (sec.get("GITHUB_TOKEN") or sec.get("GH_SYNC_TOKEN") or "").strip()
    if not token:
        return {
            "local_ok": local_ok,
            "cloud_synced": False,
            "status": "LOCAL_ONLY (Add GITHUB_TOKEN in Streamlit Secrets for reboot-proof Cloud Sync)",
        }

    repo = (sec.get("GITHUB_REPO") or DEFAULT_REPO).strip()
    branch = (sec.get("GITHUB_BRANCH") or DEFAULT_BRANCH).strip()
    api_url = f"https://api.github.com/repos/{repo}/contents/{rel_clean}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "AlgoQuantHub-CloudSync",
        "Content-Type": "application/json",
    }

    sha = None
    try:
        get_req = urllib.request.Request(f"{api_url}?ref={branch}", headers=headers, method="GET")
        with urllib.request.urlopen(get_req, timeout=6) as resp:
            existing = json.loads(resp.read().decode("utf-8"))
            sha = existing.get("sha")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            return {"local_ok": local_ok, "cloud_synced": False, "status": f"GITHUB_GET_ERR HTTP {exc.code}"}
    except Exception as exc:
        return {"local_ok": local_ok, "cloud_synced": False, "status": f"GITHUB_GET_ERR: {type(exc).__name__}"}

    body = {
        "message": commit_message,
        "content": base64.b64encode(content_str.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha

    try:
        put_req = urllib.request.Request(
            api_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=8) as resp:
            if resp.status in (200, 201):
                return {"local_ok": True, "cloud_synced": True, "status": "GITHUB_SYNCED (Reboot-Proof)"}
            return {"local_ok": True, "cloud_synced": False, "status": f"GITHUB_PUT_HTTP_{resp.status}"}
    except urllib.error.HTTPError as exc:
        return {"local_ok": True, "cloud_synced": False, "status": f"GITHUB_PUT_ERR HTTP {exc.code}"}
    except Exception as exc:
        return {"local_ok": True, "cloud_synced": False, "status": f"GITHUB_PUT_ERR: {type(exc).__name__}"}


def save_repo_files_batch(files: dict[str, str], commit_message: str) -> dict:
    """Write multiple files locally and commit all of them atomically to GitHub."""
    clean_files: dict[str, str] = {}
    for rel_path, content_str in files.items():
        rel_clean = rel_path.replace("\\", "/").lstrip("/")
        target = ROOT / rel_clean
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.write_text(content_str, encoding="utf-8")
            clean_files[rel_clean] = content_str
        except Exception as exc:
            return {"local_ok": False, "cloud_synced": False, "status": f"LOCAL_WRITE_ERROR ({rel_clean}): {exc}"}

    sec = get_runtime_secrets()
    token = (sec.get("GITHUB_TOKEN") or sec.get("GH_SYNC_TOKEN") or "").strip()
    if not token:
        return {
            "local_ok": True,
            "cloud_synced": False,
            "status": "LOCAL_ONLY (Add GITHUB_TOKEN in Streamlit Secrets for reboot-proof Cloud Sync)",
        }

    repo = (sec.get("GITHUB_REPO") or DEFAULT_REPO).strip()
    branch = (sec.get("GITHUB_BRANCH") or DEFAULT_BRANCH).strip()
    base_api = f"https://api.github.com/repos/{repo}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "AlgoQuantHub-CloudSync",
        "Content-Type": "application/json",
    }

    def _gh(method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{base_api}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        ref = _gh("GET", f"/git/ref/heads/{branch}")
        head_sha = ref["object"]["sha"]
        head_commit = _gh("GET", f"/git/commits/{head_sha}")
        base_tree = head_commit["tree"]["sha"]

        tree_items = []
        for path, text in clean_files.items():
            blob = _gh("POST", "/git/blobs", {"content": text, "encoding": "utf-8"})
            tree_items.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})

        new_tree = _gh("POST", "/git/trees", {"base_tree": base_tree, "tree": tree_items})
        new_commit = _gh(
            "POST",
            "/git/commits",
            {"message": commit_message, "tree": new_tree["sha"], "parents": [head_sha]},
        )
        _gh("PATCH", f"/git/refs/heads/{branch}", {"sha": new_commit["sha"]})
        return {"local_ok": True, "cloud_synced": True, "status": f"GITHUB_BATCH_SYNCED ({new_commit['sha'][:7]})"}
    except urllib.error.HTTPError as exc:
        return {"local_ok": True, "cloud_synced": False, "status": f"GITHUB_BATCH_ERR HTTP {exc.code}"}
    except Exception as exc:
        return {"local_ok": True, "cloud_synced": False, "status": f"GITHUB_BATCH_ERR: {type(exc).__name__}"}
