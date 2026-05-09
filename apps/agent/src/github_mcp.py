"""MCP-Use client wrapper around the GitHub MCP server.

Connects to the hosted GitHub MCP endpoint and exposes a small async helper
that fetches a repository context snapshot for agent use.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv

load_dotenv()


class RepoContext(TypedDict):
    commits: Optional[List[Dict[str, Any]]]
    pull_requests: Optional[List[Dict[str, Any]]]
    issues: Optional[List[Dict[str, Any]]]
    workflow: Optional[Dict[str, Any]]


def _client_config() -> Dict[str, Any]:
    token = os.getenv("GITHUB_TOKEN", "") or ""
    return {
        "mcpServers": {
            "github": {
                "url": "https://api.githubcopilot.com/mcp/",
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    }


def get_github_mcp_client():
    """Return an mcp-use client configured for GitHub MCP."""
    from mcp_use import MCPClient  # type: ignore

    return MCPClient.from_dict(_client_config())


def _extract_payload(result: Any) -> Any:
    if result is None:
        raise RuntimeError("GitHub MCP returned no result")

    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured

    content = getattr(result, "content", None)
    if not content:
        raise RuntimeError(
            f"GitHub MCP returned empty content. "
            f"is_error={getattr(result, 'isError', None)} raw={result!r}"
        )

    for block in content:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    raise RuntimeError(f"GitHub MCP returned no parseable content: {result!r}")


async def _call_first_available(
    session: Any,
    tool_names: List[str],
    arg_candidates: List[Dict[str, Any]],
) -> Any:
    last_error: Optional[Exception] = None
    for tool_name in tool_names:
        for args in arg_candidates:
            try:
                result = await session.call_tool(tool_name, args)
                return _extract_payload(result)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
    if last_error:
        raise last_error
    raise RuntimeError("No GitHub MCP tool candidates available")


def _as_list(payload: Any, keys: List[str]) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _normalize_commits(payload: Any) -> List[Dict[str, Any]]:
    commits = _as_list(payload, ["commits", "items", "data", "results"])
    normalized: List[Dict[str, Any]] = []
    for commit in commits[:5]:
        commit_data = commit.get("commit", {}) if isinstance(commit.get("commit"), dict) else {}
        author_data = commit.get("author", {}) if isinstance(commit.get("author"), dict) else {}
        commit_author = commit_data.get("author", {}) if isinstance(commit_data.get("author"), dict) else {}
        normalized.append(
            {
                "message": commit_data.get("message") or commit.get("message"),
                "author": author_data.get("login")
                or commit_author.get("name")
                or commit.get("author"),
            }
        )
    return normalized


def _normalize_pull_requests(payload: Any) -> List[Dict[str, Any]]:
    pulls = _as_list(payload, ["pull_requests", "pulls", "items", "data", "results"])
    normalized: List[Dict[str, Any]] = []
    for pr in pulls:
        user = pr.get("user", {}) if isinstance(pr.get("user"), dict) else {}
        normalized.append(
            {
                "title": pr.get("title"),
                "status": pr.get("state") or pr.get("status"),
                "author": user.get("login") or pr.get("author"),
            }
        )
    return normalized


def _normalize_issues(payload: Any) -> List[Dict[str, Any]]:
    issues = _as_list(payload, ["issues", "items", "data", "results"])
    normalized: List[Dict[str, Any]] = []
    for issue in issues:
        labels_raw = issue.get("labels", [])
        labels: List[str] = []
        if isinstance(labels_raw, list):
            for label in labels_raw:
                if isinstance(label, dict):
                    labels.append(str(label.get("name", "")))
                else:
                    labels.append(str(label))
        assignee_obj = issue.get("assignee", {})
        assignee = (
            assignee_obj.get("login")
            if isinstance(assignee_obj, dict)
            else assignee_obj
        )
        normalized.append(
            {
                "title": issue.get("title"),
                "labels": [label for label in labels if label],
                "assignee": assignee,
            }
        )
    return normalized


def _normalize_workflow(payload: Any) -> Dict[str, Any]:
    runs = _as_list(payload, ["workflow_runs", "runs", "items", "data", "results"])
    if runs:
        latest = runs[0]
        return {
            "status": latest.get("status"),
            "conclusion": latest.get("conclusion"),
            "name": latest.get("name"),
        }
    if isinstance(payload, dict):
        return {
            "status": payload.get("status"),
            "conclusion": payload.get("conclusion"),
            "name": payload.get("name"),
        }
    return {}


async def fetch_repo_context(owner: str, repo: str) -> RepoContext:
    """Fetch key repository context from GitHub MCP.

    If one section fails, that field is returned as None while the rest
    continue.
    """
    repo_ref = f"{owner}/{repo}"
    arg_candidates = [
        {"owner": owner, "repo": repo, "per_page": 5},
        {"owner": owner, "repo": repo, "limit": 5},
        {"owner": owner, "repo": repo},
        {"repository": repo_ref, "per_page": 5},
        {"repository": repo_ref, "limit": 5},
        {"repository": repo_ref},
        {"repo": repo_ref, "per_page": 5},
        {"repo": repo_ref, "limit": 5},
        {"repo": repo_ref},
    ]

    client = get_github_mcp_client()
    context: RepoContext = {
        "commits": None,
        "pull_requests": None,
        "issues": None,
        "workflow": None,
    }

    try:
        session = await client.create_session("github")
        if session is None:
            return context

        try:
            commits_payload = await _call_first_available(
                session,
                [
                    "list_commits",
                    "get_commits",
                    "commits",
                    "repo_commits",
                ],
                arg_candidates,
            )
            context["commits"] = _normalize_commits(commits_payload)
        except Exception:  # noqa: BLE001
            context["commits"] = None

        try:
            pulls_payload = await _call_first_available(
                session,
                [
                    "list_pull_requests",
                    "list_pulls",
                    "get_pull_requests",
                    "pull_requests",
                ],
                arg_candidates,
            )
            context["pull_requests"] = _normalize_pull_requests(pulls_payload)
        except Exception:  # noqa: BLE001
            context["pull_requests"] = None

        try:
            issues_payload = await _call_first_available(
                session,
                [
                    "list_issues",
                    "get_issues",
                    "issues",
                    "repo_issues",
                ],
                arg_candidates,
            )
            context["issues"] = _normalize_issues(issues_payload)
        except Exception:  # noqa: BLE001
            context["issues"] = None

        try:
            workflow_payload = await _call_first_available(
                session,
                [
                    "list_workflow_runs",
                    "get_workflow_runs",
                    "get_latest_workflow_run",
                    "workflow_runs",
                ],
                arg_candidates,
            )
            context["workflow"] = _normalize_workflow(workflow_payload)
        except Exception:  # noqa: BLE001
            context["workflow"] = None
    finally:
        try:
            await client.close_all_sessions()
        except Exception:  # noqa: BLE001
            pass

    return context
