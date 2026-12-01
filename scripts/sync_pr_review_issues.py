#!/usr/bin/env python3
"""Sync actionable CodeRabbit / PR bot inline review comments into deduplicated GitHub Issues.

Usage (local CLI or GitHub Actions):
    python scripts/sync_pr_review_issues.py --repo sharmanjeurkar-dev/brainy.ai-llm-orchestrator --pr 2
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from typing import Any

BOT_LOGINS = {"coderabbitai[bot]", "greptile-apps[bot]"}
COMMENT_MARKER_TEMPLATE = "<!-- review-comment-id: {comment_id} -->"


def _run_gh(args: list[str]) -> str:
    proc = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def ensure_labels(repo: str) -> None:
    """Ensure standard PR-review triage labels exist on the repository."""
    desired = [
        ("pr-review", "1d76db", "Actionable finding converted from automated PR review"),
        ("coderabbit", "ff6f00", "Reported by CodeRabbit AI review"),
        ("severity:major", "d73a4a", "Major functional, stability, or correctness issue"),
        ("severity:minor", "fbca04", "Minor correctness or maintainability improvement"),
        ("security", "b60205", "Security isolation or trust-boundary hardening"),
    ]
    for name, color, desc in desired:
        subprocess.run(
            ["gh", "label", "create", name, "--repo", repo, "--color", color, "--description", desc, "--force"],
            capture_output=True,
            text=True,
            check=False,
        )


def parse_coderabbit_comment(comment: dict[str, Any], pr_number: int, repo: str) -> dict[str, Any]:
    """Extract severity, title, clean description, and proposed fix prompt from a bot review comment."""
    raw_body = str(comment.get("body", ""))
    path = str(comment.get("path", "unknown"))
    line = comment.get("line") or comment.get("original_line") or 1
    html_url = str(comment.get("html_url", f"https://github.com/{repo}/pull/{pr_number}"))

    severity = "Major" if re.search(r"\bMajor\b|\bCritical\b", raw_body, re.IGNORECASE) else "Minor"
    is_security = bool(re.search(r"Security|CWE-\d+|Injection", raw_body, re.IGNORECASE))

    # Extract bold headline e.g. **Validate the final repair before returning it.**
    headlines = re.findall(r"\*\*([^*\n]{10,120})\*\*", raw_body)
    filtered = [
        h.strip().rstrip(".")
        for h in headlines
        if not any(tag in h for tag in ("Major", "Minor", "Security", "Functional", "Stability", "Quick win", "Heavy lift", "Reachability", "Exploitability", "CWE", "Data Integrity"))
    ]
    summary = filtered[0] if filtered else f"Review finding in {path}:{line}"

    # Extract embedded agent/fix prompt block if present
    prompt_match = re.search(r"```\n(.*?)```", raw_body, flags=re.DOTALL)
    proposed_fix = prompt_match.group(1).strip() if prompt_match else "Inspect inline diff and patch the highlighted logic."

    # Strip HTML comments and details wrappers for clean human-readable description
    clean_desc = re.sub(r"<!--.*?-->", "", raw_body, flags=re.DOTALL)
    clean_desc = re.sub(r"<details>.*?</details>", "", clean_desc, flags=re.DOTALL)
    clean_desc = re.sub(r"<[^>]+>", "", clean_desc).strip()

    labels = ["pr-review", "coderabbit", "severity:major" if severity == "Major" else "severity:minor"]
    if is_security:
        labels.append("security")

    comment_id = comment["id"]
    body = (
        f"{COMMENT_MARKER_TEMPLATE.format(comment_id=comment_id)}\n"
        f"### 🔗 Source\n"
        f"- **Pull Request:** #{pr_number}\n"
        f"- **Location:** `{path}:{line}` ([View inline review comment]({html_url}))\n"
        f"- **Severity:** {severity}{' · Security' if is_security else ''}\n\n"
        f"---\n\n"
        f"### 🔍 Detailed Description\n"
        f"{clean_desc}\n\n"
        f"---\n\n"
        f"### 🛠️ Proposed Solution\n"
        f"```text\n{proposed_fix}\n```\n"
    )
    return {
        "title": f"[PR #{pr_number} · {severity}] {summary} ({path}:{line})",
        "body": body,
        "labels": labels,
        "comment_id": comment_id,
    }


def sync_pr_issues(repo: str, pr_number: int) -> list[str]:
    """Fetch PR comments, skip already-synced IDs, and create missing GitHub Issues."""
    ensure_labels(repo)

    existing_raw = _run_gh(
        ["issue", "list", "--repo", repo, "--state", "all", "--limit", "200", "--json", "number,body,url"]
    )
    existing_issues: list[dict[str, Any]] = json.loads(existing_raw)
    existing_bodies = "\n".join(str(item.get("body", "")) for item in existing_issues)

    comments_raw = _run_gh(["api", "--paginate", f"repos/{repo}/pulls/{pr_number}/comments"])
    comments: list[dict[str, Any]] = json.loads(comments_raw)

    created_urls: list[str] = []
    for comment in comments:
        login = str((comment.get("user") or {}).get("login", ""))
        if login not in BOT_LOGINS:
            continue
        cid = comment["id"]
        marker = COMMENT_MARKER_TEMPLATE.format(comment_id=cid)
        if marker in existing_bodies:
            continue

        parsed = parse_coderabbit_comment(comment, pr_number=pr_number, repo=repo)
        label_args: list[str] = []
        for lb in parsed["labels"]:
            label_args.extend(["--label", lb])

        out = _run_gh(
            [
                "issue",
                "create",
                "--repo",
                repo,
                "--title",
                parsed["title"],
                "--body",
                parsed["body"],
                *label_args,
            ]
        ).strip()
        created_urls.append(out)
        print(f"Created issue for comment {cid}: {out}")
        time.sleep(1.5)

    return created_urls


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync PR bot review comments into GitHub Issues.")
    parser.add_argument("--repo", required=True, help="owner/repo (e.g. sharmanjeurkar-dev/brainy.ai-llm-orchestrator)")
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    args = parser.parse_args()
    urls = sync_pr_issues(args.repo, args.pr)
    print(f"Sync complete. Created {len(urls)} new issue(s).")


if __name__ == "__main__":
    main()
