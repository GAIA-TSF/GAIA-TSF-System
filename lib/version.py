from pathlib import Path
from typing import Optional, Tuple

GIT_DIR = Path(__file__).resolve().parent.parent / '.git'


def git_commit(git_dir: Path = GIT_DIR) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(commit hash, branch)`` of the code being run.

    Read directly from the ``.git`` directory, so neither the ``git`` binary
    (missing in the runtime Docker image) nor matching file ownership is
    required. Branch is None for detached HEAD. Returns ``(None, None)`` if
    git metadata is not available.
    """
    try:
        head = (git_dir / 'HEAD').read_text().strip()
        if not head.startswith('ref: '):
            return head, None  # detached HEAD
        ref = head[5:]
        branch = ref.removeprefix('refs/heads/')
        if (git_dir / ref).is_file():
            return (git_dir / ref).read_text().strip(), branch
        # ref may be stored only in packed-refs (e.g. after git gc)
        for line in (git_dir / 'packed-refs').read_text().splitlines():
            if line.endswith(f' {ref}'):
                return line.split()[0], branch
        return None, branch
    except OSError:
        return None, None
