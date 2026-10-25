# ASL Detection

Reconhecimento em tempo real do alfabeto da Língua Gestual Americana (ASL, letras A–Z) pela câmara. Trabalho prático de Aprendizagem Automática (LESTI, Universidade do Algarve, 2025/2026), com o dataset [SignAlphaSet](https://data.mendeley.com/datasets/8fmvr9m98w/1).

## Fases

| Pasta | O que faz |
|---|---|
| `phase1/` | Extrai os 21 landmarks da mão de cada imagem com MediaPipe e gera um CSV estruturado. |
| `phase2/` | Notebook de treino: normalização relativa ao pulso, split 60/20/20 estratificado, GridSearchCV (5 folds) com SVM, KNN e Random Forest. |
| `phase3_4/` | API Flask (`/predict`) que serve o melhor modelo (SVM) e GUI em Tkinter que lê a câmara, extrai os landmarks e mostra a letra prevista, a confiança e a latência. |

## Resultados (conjunto de teste, 86 142 amostras no total)

| Modelo | F1 |
|---|---|
| SVM (RBF, C=10) | 0,994 |
| KNN (k=3, manhattan) | 0,992 |
| Random Forest | 0,992 |

As letras J e Z envolvem movimento e não são bem reconhecidas a partir de uma imagem estática.

## Como executar

```bash
pip install -r requirements.txt
cd phase3_4
python api_server.py   # API em http://127.0.0.1:5000
python GUI.py          # noutra janela
```

Os datasets (CSV e imagens) não estão no repositório por causa do tamanho.
