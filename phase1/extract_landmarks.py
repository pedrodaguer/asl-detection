"""
Dataset SignAlphaSet - Processamento Simples
Itera sobre pastas A-Z, extrai landmarks e salva em CSV
"""

import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from hand_landmark_extractor import HandLandmarkExtractor
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def processar_dataset(dataset_path="../data/raw/asl_alphabet_train/asl_alphabet_train", output_path="./processed_dataset"):
    """
    Itera sobre pastas A-Z, extrai landmarks e salva em CSV.

    Args:
        dataset_path: Caminho para pasta com subpastas A-Z
        output_path: Caminho para salvar o CSV
    """

    # Criar pasta de saída
    Path(output_path).mkdir(parents=True, exist_ok=True)

    # Inicializar extrator
    extractor = HandLandmarkExtractor(static_image_mode=True, max_num_hands=2)

    # Lista para acumular dados
    dados = []

    # Nomes dos landmarks
    landmark_names = extractor.landmark_names

    # Iterar sobre pastas A-Z
    dataset_dir = Path(dataset_path)
    letras = sorted(
        [f for f in dataset_dir.iterdir() if f.is_dir() and len(f.name) == 1]
    )

    logger.info(f"Encontradas {len(letras)} pastas: {[f.name for f in letras]}")

    for letra_dir in letras:
        letra = letra_dir.name

        # Obter imagens na pasta
        imagens = [
            f
            for f in letra_dir.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ]

        logger.info(f"\nProcessando letra '{letra}': {len(imagens)} imagens")

        # Processar cada imagem
        for img_path in tqdm(imagens, desc=f"Letra {letra}", unit="img"):
            try:
                # Carregar imagem
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                # Extrair landmarks
                hands_data = extractor.process_image_landmarks(img)

                # Processar cada mão detectada
                for hand_data in hands_data:
                    handedness = hand_data.get("handedness", "Unknown")
                    landmarks = hand_data.get("landmarks_normalized", None)

                    if landmarks is not None and len(landmarks) == 21:
                        # Criar linha do dataset
                        row = {
                            "image_path": img_path.name,
                            "letter": letra,
                            "hand": handedness,
                        }

                        # Adicionar coordenadas dos 21 landmarks
                        for idx, name in enumerate(landmark_names):
                            row[f"{name}_x"] = float(landmarks[idx, 0])
                            row[f"{name}_y"] = float(landmarks[idx, 1])
                            row[f"{name}_z"] = float(landmarks[idx, 2])

                        dados.append(row)

            except Exception as e:
                logger.warning(f"Erro ao processar {img_path.name}: {e}")
                continue

    # Converter para DataFrame
    df = pd.DataFrame(dados)

    # Salvar em CSV
    csv_path = Path(output_path) / "kaggle_dataset.csv"
    df.to_csv(csv_path, index=False)

    logger.info(f"\n✓ Dataset salvo: {csv_path}")
    logger.info(f"  Total de amostras: {len(df)}")
    logger.info(f"  Total de colunas: {len(df.columns)}")
    logger.info(f"  Shape: {df.shape}")

    return df


if __name__ == "__main__":
    # Executar processamento
    df = processar_dataset(
        dataset_path="../data/raw/asl_alphabet_train/asl_alphabet_train", output_path="./processed_dataset"
    )