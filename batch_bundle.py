"""Batch-bundle multiple Hugging Face repositories into minimal ModelScope commits.

Designed to avoid ModelScope commit-frequency rate limits by:
1. Staging files from multiple Hugging Face sources into one local directory per target ModelScope repo;
2. Optionally packing multi-file dataset subsets into single `.tar.gz` archives;
3. Performing at most ONE `upload_folder` commit per target ModelScope repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from ms2hf import (
    HuggingFaceBackend,
    ModelScopeBackend,
    _compile_regexes,
    _matches_filters,
    _normalise_repo_type,
    _with_retries,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_bundle_target(
    target_cfg: Dict[str, Any],
    *,
    hf: HuggingFaceBackend,
    ms: ModelScopeBackend,
    work_root: Path,
    dry_run: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    target_repo = target_cfg["target_repo"]
    target_type = _normalise_repo_type(target_cfg.get("repo_type", "model"))
    private = bool(target_cfg.get("private", False))
    workers = int(target_cfg.get("workers", 6))

    print(f"\n============================================================")
    print(f"Target ModelScope [{target_type}]: {target_repo}")
    print(f"============================================================", flush=True)

    if not dry_run:
        ms.create_repo(target_repo, target_type, private=private)

    existing_paths = set()
    try:
        existing_paths = {x.path for x in ms.list_files(target_repo, target_type, "master")}
        print(f"Target currently has {len(existing_paths)} file(s): {sorted(existing_paths)[:15]}", flush=True)
    except Exception as exc:
        print(f"Note: could not list target repo yet ({exc})", flush=True)

    stage_dir = Path(tempfile.mkdtemp(prefix="ms2hf-bundle-", dir=str(work_root)))
    manifest_records: List[Dict[str, Any]] = []
    staged_count = 0

    try:
        for src in target_cfg["sources"]:
            src_repo = src["source_repo"]
            src_type = _normalise_repo_type(src.get("repo_type", target_type))
            revision = src.get("revision")
            dest_prefix = src.get("dest_prefix", "").strip("/")
            pack_tar = src.get("pack_tar_gz")
            inc = _compile_regexes(src.get("include_regex", []))
            exc = _compile_regexes(src.get("exclude_regex", []))

            if pack_tar and not force and pack_tar in existing_paths:
                print(f"[SKIP] Archive {pack_tar} already exists in {target_repo}", flush=True)
                continue

            all_files = hf.list_files(src_repo, src_type, revision)
            matched = [it for it in all_files if _matches_filters(it.path, inc, exc)]
            if not matched:
                raise RuntimeError(f"0 files matched in {src_repo} ({src_type}) for rules {src.get('include_regex')}")

            if not pack_tar and not force:
                matched = [
                    it for it in matched
                    if (f"{dest_prefix}/{it.path}" if dest_prefix else it.path) not in existing_paths
                ]
                if not matched:
                    print(f"[SKIP] All matched files from {src_repo} already exist in {target_repo}", flush=True)
                    continue

            print(f"[FETCH] {src_repo} ({src_type}): downloading {len(matched)} file(s)...", flush=True)
            if dry_run:
                for it in matched[:10]:
                    print(f"  dry-run: {it.path}")
                staged_count += len(matched)
                continue

            dl_tmp = Path(tempfile.mkdtemp(prefix="dl-", dir=str(work_root)))
            try:
                def _dl(item_path: str) -> Path:
                    out_box: List[Optional[Path]] = [None]

                    def act() -> None:
                        out_box[0] = hf.download_file(src_repo, src_type, revision, item_path, dl_tmp, False)

                    _with_retries(act, max_retries=4, retry_sleep=8.0, retry_label=f"HF download {src_repo}:{item_path}")
                    assert out_box[0] is not None
                    return out_box[0]

                with ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as pool:
                    local_paths = list(pool.map(lambda x: _dl(x.path), matched))

                shutil.rmtree(dl_tmp / ".cache", ignore_errors=True)

                if pack_tar:
                    tar_dest = stage_dir / pack_tar
                    tar_dest.parent.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(tar_dest, "w:gz", compresslevel=1) as tf:
                        for it, lp in zip(matched, local_paths):
                            arcname = f"{dest_prefix}/{it.path}" if dest_prefix else it.path
                            tf.add(lp, arcname=arcname)
                    sz = tar_dest.stat().st_size
                    digest = _sha256(tar_dest)
                    print(f"[PACKED] {pack_tar}: {len(matched)} files -> {sz / 1e6:.2f} MB (sha256={digest[:12]})", flush=True)
                    manifest_records.append({
                        "artifact": pack_tar,
                        "source_repo": src_repo,
                        "source_type": src_type,
                        "num_files": len(matched),
                        "size_bytes": sz,
                        "sha256": digest,
                    })
                    staged_count += 1
                else:
                    for it, lp in zip(matched, local_paths):
                        rel = f"{dest_prefix}/{it.path}" if dest_prefix else it.path
                        dst = stage_dir / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(lp), str(dst))
                        sz = dst.stat().st_size
                        manifest_records.append({
                            "artifact": rel,
                            "source_repo": src_repo,
                            "source_type": src_type,
                            "num_files": 1,
                            "size_bytes": sz,
                            "sha256": _sha256(dst),
                        })
                        staged_count += 1
            finally:
                shutil.rmtree(dl_tmp, ignore_errors=True)

        if dry_run or staged_count == 0:
            print(f"Nothing new to upload for {target_repo} (dry_run={dry_run}, staged={staged_count}).", flush=True)
            return {"target_repo": target_repo, "uploaded_artifacts": 0, "dry_run": dry_run}

        manifest_file = stage_dir / "bundle_manifest.json"
        manifest_file.write_text(
            json.dumps(
                {
                    "target_repo": target_repo,
                    "repo_type": target_type,
                    "generated_at_unix": time.time(),
                    "artifacts": manifest_records,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        total_bytes = sum(r["size_bytes"] for r in manifest_records)
        commit_msg = f"bundle sync: {len(manifest_records)} artifact(s) ({total_bytes / 1e6:.1f} MB) in single commit"
        print(f"[UPLOAD SINGLE COMMIT] {target_repo}: {commit_msg}", flush=True)

        _with_retries(
            lambda: ms.upload_folder(target_repo, target_type, stage_dir, commit_msg),
            max_retries=4,
            retry_sleep=20.0,
            retry_label=f"ModelScope single-commit upload_folder {target_repo}",
        )
        print(f"[DONE] {target_repo} uploaded in 1 single commit!", flush=True)
        return {"target_repo": target_repo, "uploaded_artifacts": len(manifest_records), "total_mb": round(total_bytes / 1e6, 2)}
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="Path to bundle JSON manifest")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/ms2hf-bundle-work"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or None)
    ap.add_argument("--ms-token", default=os.environ.get("MS_TOKEN") or None)
    args = ap.parse_args()

    cfg = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.work_dir.mkdir(parents=True, exist_ok=True)

    hf = HuggingFaceBackend(token=args.hf_token)
    ms = ModelScopeBackend(token=args.ms_token)

    summaries = []
    targets = cfg["targets"]
    for idx, tcfg in enumerate(targets):
        if idx > 0 and not args.dry_run:
            # Brief polite pause between distinct repo commits to avoid ModelScope burst control.
            time.sleep(8.0)
        res = run_bundle_target(tcfg, hf=hf, ms=ms, work_root=args.work_dir, dry_run=args.dry_run, force=args.force)
        summaries.append(res)

    print("\n=== ALL BUNDLE TARGETS COMPLETE ===")
    print(json.dumps(summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
