"""Resolve member A's data and verify it on local and AI Studio runtimes."""

import hashlib


SPLIT_FILENAME = "cifar10_catdog_splits.npz"


def default_member_a(project_root):
    platform_dir = project_root.parent / "member_a"
    if platform_dir.is_dir():
        return platform_dir
    return project_root.parent / "A部分提交-数据准备与平台环境"


def resolve_artifacts_dir(member_a, explicit_dir=None):
    if explicit_dir is not None:
        return explicit_dir.resolve()
    standard_dir = member_a / "artifacts"
    platform_dir = member_a / "artifacts_aistudio"
    if not (standard_dir / SPLIT_FILENAME).is_file() and (platform_dir / SPLIT_FILENAME).is_file():
        return platform_dir
    return standard_dir


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
