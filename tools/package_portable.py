"""포터블 배포 ZIP 생성 및 무결성/SHA-256 체크섬 검증 (명세서 14장).

사용자 녹음·전사·로그·작업 기록을 제외하고 앱·라이브러리·동봉 모델·사용 안내·라이선스를 포함한다.
"""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DATA_SUBDIRS = {"recordings", "jobs", "logs"}
EXCLUDED_FILES = {"errors.log"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_portable_zip(
    dist_dir: Path | None = None,
    output_zip: Path | None = None,
    include_models: bool = True,
) -> tuple[Path, str]:
    dist_dir = Path(dist_dir or (ROOT / "dist" / "VoiceWriter")).resolve()
    if not dist_dir.exists():
        raise FileNotFoundError(f"먼저 tools/build_portable.py를 실행하세요: {dist_dir}")

    output_zip = Path(output_zip or (ROOT / "dist" / "VoiceWriter-portable-win64.zip")).resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    # 사용 안내 복사
    readme_src = ROOT / "README.md"
    if readme_src.exists():
        shutil.copy2(readme_src, dist_dir / "README.md")

    # 동봉 모델 복사 (사용자 녹음/로그/작업 기록 제외)
    models_src = ROOT / "data" / "models"
    if include_models and models_src.exists():
        models_dst = dist_dir / "data" / "models"
        shutil.copytree(models_src, models_dst, dirs_exist_ok=True)

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in dist_dir.rglob("*"):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(dist_dir)
            parts = rel.parts
            if len(parts) >= 2 and parts[0] == "data" and parts[1] in EXCLUDED_DATA_SUBDIRS:
                continue
            if rel.name in EXCLUDED_FILES:
                continue
            zf.write(file_path, arcname=str(Path("VoiceWriter") / rel))

    # ZIP 무결성 검증
    with zipfile.ZipFile(output_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP 무결성 검증 실패: {bad}")

    sha256 = compute_sha256(output_zip)
    sha_file = output_zip.with_suffix(output_zip.suffix + ".sha256")
    sha_file.write_text(f"{sha256}  {output_zip.name}\n", encoding="utf-8")
    return output_zip, sha256


if __name__ == "__main__":
    zip_path, digest = package_portable_zip()
    print(f"ZIP 생성 완료: {zip_path}")
    print(f"SHA-256: {digest}")
