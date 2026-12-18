"""Empacotador auxiliar de Datasets privados do Kaggle para Zero Redownload (Secao 4 e 10).

Prepara os manifestos e scripts de empacotamento para:
1. video-factory-weights (/kaggle/input/video-factory-weights/)
2. video-factory-wheels  (/kaggle/input/video-factory-wheels/)

Por seguranca operacional:
- Opera em modo DRY-RUN / preparacao local por padrao.
- Jamais publica nada na internet nem invoca a API do Kaggle sem confirmacao explicita externa.
- Mantem o ModelRegistryConfig honesto com os flags TODO(T4-VALIDATION) para validacao na T4 real.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from schemas import ModelRegistryConfig

DEFAULT_KAGGLE_WHEELS: tuple[str, ...] = (
    "pydantic>=2.7,<3.0",
    "google-api-python-client>=2.120,<3.0",
    "google-auth>=2.28,<3.0",
    "fastapi>=0.111,<1.0",
    "uvicorn>=0.29,<1.0",
    "python-multipart>=0.0.9,<1.0",
    "accelerate>=0.30,<1.0",
    "bitsandbytes>=0.43,<1.0",
    "diffusers>=0.29,<1.0",
    "transformers>=4.42,<5.0",
    "opencv-python-headless>=4.9,<5.0",
)


@dataclass
class DatasetBundleLayout:
    weights_dir: Path
    wheels_dir: Path
    weights_metadata_file: Path
    wheels_metadata_file: Path
    install_script_file: Path
    registry_manifest_file: Path


def prepare_kaggle_dataset_bundles(
    output_dir: str | Path,
    *,
    kaggle_username_slug: str = "seu-usuario-kaggle",
    registry: ModelRegistryConfig | None = None,
) -> DatasetBundleLayout:
    """Gera estrutura de metadados e scripts de instalacao offline para os 2 Datasets privados do Kaggle."""
    base = Path(output_dir).resolve()
    reg = registry or ModelRegistryConfig()

    weights_dir = base / "video-factory-weights"
    wheels_dir = base / "video-factory-wheels"
    weights_dir.mkdir(parents=True, exist_ok=True)
    wheels_dir.mkdir(parents=True, exist_ok=True)

    # Cria subpastas esperadas pelo ModelRegistryConfig para cada slot de motor
    for entry in reg.engines.values():
        slot_folder = weights_dir / entry.weights_relpath
        slot_folder.mkdir(parents=True, exist_ok=True)
        readme_slot = slot_folder / "SLOT_README.txt"
        readme_slot.write_text(
            f"Slot: {entry.slot}\n"
            f"Device Alvo: {entry.device}\n"
            f"Engine Configurada: {entry.engine_id}\n"
            f"Quantizacao: {entry.quantization}\n"
            f"VRAM Estimada: {entry.estimated_vram_gb} GB\n"
            f"Validado na T4: {entry.validated_on_kaggle_t4}\n"
            f"Nota: {entry.validation_todo}\n",
            encoding="utf-8",
        )

    weights_meta = {
        "title": "Video Factory Weights Private",
        "id": f"{kaggle_username_slug}/video-factory-weights",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    weights_metadata_file = weights_dir / "dataset-metadata.json"
    weights_metadata_file.write_text(json.dumps(weights_meta, indent=2) + "\n", encoding="utf-8")

    registry_manifest_file = weights_dir / "weights_registry_manifest.json"
    registry_manifest_file.write_text(reg.model_dump_json(indent=2) + "\n", encoding="utf-8")

    wheels_meta = {
        "title": "Video Factory Wheels Private",
        "id": f"{kaggle_username_slug}/video-factory-wheels",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    wheels_metadata_file = wheels_dir / "dataset-metadata.json"
    wheels_metadata_file.write_text(json.dumps(wheels_meta, indent=2) + "\n", encoding="utf-8")

    req_file = wheels_dir / "requirements-wheels.txt"
    req_file.write_text("\n".join(DEFAULT_KAGGLE_WHEELS) + "\n", encoding="utf-8")

    install_script_file = wheels_dir / "install_offline_wheels.sh"
    install_script_file.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'WHEELS_DIR="${{1:-{reg.wheels_root}}}"\n'
        'pip install --no-index --find-links="$WHEELS_DIR" -r "$WHEELS_DIR/requirements-wheels.txt"\n',
        encoding="utf-8",
    )

    return DatasetBundleLayout(
        weights_dir=weights_dir,
        wheels_dir=wheels_dir,
        weights_metadata_file=weights_metadata_file,
        wheels_metadata_file=wheels_metadata_file,
        install_script_file=install_script_file,
        registry_manifest_file=registry_manifest_file,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepara estrutura local dos Datasets privados do Kaggle.")
    parser.add_argument("--output-dir", default="./dist_kaggle_bundles", help="Pasta local de staging dos pacotes")
    parser.add_argument("--kaggle-user", default="seu-usuario-kaggle", help="Slug do usuario no Kaggle")
    args = parser.parse_args()

    layout = prepare_kaggle_dataset_bundles(args.output_dir, kaggle_username_slug=args.kaggle_user)
    print(f"[DRY-RUN OK] Bundles preparados localmente sem upload externo:")
    print(f" - Weights: {layout.weights_dir}")
    print(f" - Wheels : {layout.wheels_dir}")
    print("Para empacotar wheels reais antes do upload manual:")
    print(f"  pip download -r {layout.wheels_dir / 'requirements-wheels.txt'} -d {layout.wheels_dir}")
    print("Para criar os datasets privados manualmente quando autorizado:")
    print(f"  kaggle datasets create -p {layout.weights_dir} --dir-mode zip")
    print(f"  kaggle datasets create -p {layout.wheels_dir} --dir-mode zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
