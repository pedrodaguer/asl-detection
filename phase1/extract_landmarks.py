import os
import cv2
import json
import numpy as np
from hand_landmark_extractor import HandLandmarkExtractor
import pandas as pd


class LandmarkBatchProcessor:
    """
    Processa todas as imagens do dataset e extrai landmarks
    """

    def __init__(self, dataset_path, output_path):
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.extractor = HandLandmarkExtractor()
        self.landmarks_data = []

    def process_dataset(self):
        """
        Itera sobre todas as pastas (A-Z) e processa as imagens
        """
        print("=" * 70)
        print("INICIANDO EXTRAÇÃO DE LANDMARKS")
        print("=" * 70)

        # Listar todas as pastas (letras A-Z)
        letter_folders = sorted(
            [
                d
                for d in os.listdir(self.dataset_path)
                if os.path.isdir(os.path.join(self.dataset_path, d))
            ]
        )

        total_images = 0
        successful_extractions = 0
        failed_extractions = 0

        for letter_idx, letter in enumerate(letter_folders):
            letter_path = os.path.join(self.dataset_path, letter)
            image_files = [
                f
                for f in os.listdir(letter_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(
                f"\n[{letter_idx + 1}/{len(letter_folders)}] Processando letra: {letter}"
            )
            print(f"    Total de imagens: {len(image_files)}")

            for img_idx, image_file in enumerate(image_files):
                image_path = os.path.join(letter_path, image_file)

                try:
                    image = cv2.imread(image_path)

                    if image is None:
                        failed_extractions += 1
                        continue

                    hands_data = self.extractor.process_image_landmarks(image)

                    if not hands_data:  # Se lista vazia, nenhuma mão detectada
                        failed_extractions += 1
                        continue

                    left_hand_landmarks = None
                    right_hand_landmarks = None
                    detected_hands = []

                    for hand_data in hands_data:
                        handedness = hand_data["handedness"]
                        landmarks_norm = hand_data["landmarks_normalized"]

                        detected_hands.append(handedness)

                        if handedness == "Left":
                            left_hand_landmarks = landmarks_norm.tolist()
                        elif handedness == "Right":
                            right_hand_landmarks = landmarks_norm.tolist()

                    data_point = {
                        "letter": letter,
                        "image_filename": image_file,
                        "image_path": image_path,
                        "left_hand_landmarks": left_hand_landmarks,
                        "right_hand_landmarks": right_hand_landmarks,
                        "detected_hands": detected_hands,
                    }

                    self.landmarks_data.append(data_point)
                    successful_extractions += 1

                    if (img_idx + 1) % 10 == 0:
                        print(
                            f"    ✓ Processadas {img_idx + 1}/{len(image_files)} imagens"
                        )

                except Exception as e:
                    print(f"    ❌ Erro ao processar {image_file}: {str(e)}")
                    failed_extractions += 1
                    continue

                total_images += 1

        # Resumo
        print("\n" + "=" * 70)
        print("RESUMO DA EXTRAÇÃO")
        print("=" * 70)
        print(f"Total de imagens processadas: {total_images}")
        print(f"Extrações bem-sucedidas: {successful_extractions}")
        print(f"Extrações falhadas: {failed_extractions}")
        print(f"Taxa de sucesso: {(successful_extractions / total_images * 100):.2f}%")

        return self.landmarks_data

    def save_dataset(self):
        """
        Guardar o dataset de landmarks em formato estruturado
        """
        print("\n" + "=" * 70)
        print("GUARDANDO DATASET PROCESSADO")
        print("=" * 70)

        # Criar pasta de saída se não existir
        os.makedirs(self.output_path, exist_ok=True)

        # 1. Guardar em JSON (formato legível)
        json_path = os.path.join(self.output_path, "landmarks_dataset.json")
        with open(json_path, "w") as f:
            json.dump(self.landmarks_data, f, indent=2)
        print(f"✓ Dataset guardado em JSON: {json_path}")

        # 2. Guardar em CSV (para análise rápida)
        csv_path = os.path.join(self.output_path, "landmarks_dataset.csv")

        # Preparar dados para CSV (uma linha por imagem)
        csv_data = []
        for data_point in self.landmarks_data:
            row = {
                "letter": data_point["letter"],
                "image_filename": data_point["image_filename"],
                "num_hands_detected": len(
                    [h for h in data_point["detected_hands"] if h is not None]
                ),
                "has_left_hand": data_point["left_hand_landmarks"] is not None,
                "has_right_hand": data_point["right_hand_landmarks"] is not None,
            }

            # Adicionar coordenadas (se existirem)
            if data_point["left_hand_landmarks"] is not None:
                for i, coord in enumerate(data_point["left_hand_landmarks"]):
                    row[f"left_x_{i}"] = coord
                    row[f"left_y_{i}"] = coord
                    row[f"left_z_{i}"] = coord

            if data_point["right_hand_landmarks"] is not None:
                for i, coord in enumerate(data_point["right_hand_landmarks"]):
                    row[f"right_x_{i}"] = coord
                    row[f"right_y_{i}"] = coord
                    row[f"right_z_{i}"] = coord

            csv_data.append(row)

        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        print(f"✓ Dataset guardado em CSV: {csv_path}")

        # 3. Guardar em NumPy (para ML rápido)
        npy_path = os.path.join(self.output_path, "landmarks_array.npy")

        # Preparar array de landmarks (64 features por amostra)
        # 21 pontos × 3 coords × 2 mãos = 126 features (se ambas as mãos presentes)
        # Para simplificar: usar sempre 63 features (uma mão por amostra)
        landmarks_array = []
        labels = []

        for data_point in self.landmarks_data:
            # Priorizar mão direita se presente, senão esquerda
            if data_point["right_hand_landmarks"] is not None:
                landmarks = np.array(data_point["right_hand_landmarks"]).flatten()
            elif data_point["left_hand_landmarks"] is not None:
                landmarks = np.array(data_point["left_hand_landmarks"]).flatten()
            else:
                continue  # Ignorar se nenhuma mão detectada

            landmarks_array.append(landmarks)
            labels.append(data_point["letter"])

        landmarks_array = np.array(landmarks_array)
        labels = np.array(labels)

        np.save(os.path.join(self.output_path, "X_landmarks.npy"), landmarks_array)
        np.save(os.path.join(self.output_path, "y_labels.npy"), labels)

        print(f"✓ Array de landmarks guardado: {landmarks_array.shape}")
        print(f"✓ Labels guardados: {len(labels)} amostras")

        # 4. Guardar estatísticas
        stats = {
            "total_samples": len(self.landmarks_data),
            "total_letters": len(set([d["letter"] for d in self.landmarks_data])),
            "samples_per_letter": {},
            "images_with_left_hand": len(
                [d for d in self.landmarks_data if d["left_hand_landmarks"] is not None]
            ),
            "images_with_right_hand": len(
                [
                    d
                    for d in self.landmarks_data
                    if d["right_hand_landmarks"] is not None
                ]
            ),
            "images_with_both_hands": len(
                [
                    d
                    for d in self.landmarks_data
                    if d["left_hand_landmarks"] is not None
                    and d["right_hand_landmarks"] is not None
                ]
            ),
        }

        # Contar por letra
        for data_point in self.landmarks_data:
            letter = data_point["letter"]
            if letter not in stats["samples_per_letter"]:
                stats["samples_per_letter"][letter] = 0
            stats["samples_per_letter"][letter] += 1

        stats_path = os.path.join(self.output_path, "extraction_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        print(f"\n✓ Estatísticas guardadas: {stats_path}")
        print(f"  - Total de amostras: {stats['total_samples']}")
        print(f"  - Mãos esquerdas detectadas: {stats['images_with_left_hand']}")
        print(f"  - Mãos direitas detectadas: {stats['images_with_right_hand']}")
        print(f"  - Ambas as mãos detectadas: {stats['images_with_both_hands']}")


# ============================================================================
# MAIN: EXECUTAR PROCESSAMENTO
# ============================================================================

if __name__ == "__main__":
    # Configurar caminhos
    DATASET_PATH = "../data/raw"  # Path para o dataset descompactado
    OUTPUT_PATH = "../data/processed"  # Path para guardar dados processados

    # Validar que o dataset existe
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERRO: Dataset não encontrado em {DATASET_PATH}")
        print("Por favor, descompackte o SignAlphaSet em ./data/raw/")
        exit(1)

    # Criar processador e executar
    processor = LandmarkBatchProcessor(DATASET_PATH, OUTPUT_PATH)

    # Processar todas as imagens
    landmarks_data = processor.process_dataset()

    # Guardar resultados
    processor.save_dataset()

    print("\n" + "=" * 70)
    print("✅ FASE 1 CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    print(f"\nDataset processado guardado em: {OUTPUT_PATH}")
    print("\nArquivos gerados:")
    print(f"  • landmarks_dataset.json   (formato JSON completo)")
    print(f"  • landmarks_dataset.csv    (formato tabulado)")
    print(f"  • X_landmarks.npy          (features para ML)")
    print(f"  • y_labels.npy             (labels para ML)")
    print(f"  • extraction_stats.json    (estatísticas)")
