"""Reject test repository files in the Git index and outgoing commit history."""

import subprocess
import sys


def forbidden(paths):
    return [
        path for path in paths if path.startswith("test-repos/") and path != "test-repos/README.md"
    ]


def git_names(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8").replace("\n", "").split("\0")


def main():
    blocked = forbidden(git_names("ls-files", "-z", "--", "test-repos"))
    if "--history" in sys.argv:
        blocked += forbidden(
            git_names("log", "--format=", "--name-only", "-z", "HEAD", "--", "test-repos")
        )
    if "--pre-push" in sys.argv:
        for line in sys.stdin:
            _, local_sha, _, remote_sha = line.split()
            if set(local_sha) == {"0"}:
                continue
            revision = local_sha if set(remote_sha) == {"0"} else f"{remote_sha}..{local_sha}"
            # Scan touched paths as well, so adding then deleting a repo cannot leak it in history.
            blocked += forbidden(
                git_names("log", "--format=", "--name-only", "-z", revision, "--", "test-repos")
            )
    if blocked:
        print(
            "Không được commit/push repo thử nghiệm: " + ", ".join(sorted(set(blocked))),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

