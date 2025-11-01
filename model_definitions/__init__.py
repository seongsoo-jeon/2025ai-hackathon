"""
모델 레지스트리

새로운 모델을 추가하려면:
1. model_definitions 폴더에 모델 클래스 파일 추가 (예: transformer.py)
2. 이 파일에서 import 후 MODEL_REGISTRY에 등록
"""

from model_definitions.bilstm import BiLSTM
from model_definitions.cnnlstm import CnnBiLSTM
from model_definitions.cnnlstmattn import CnnBiLSTMAttention
from model_definitions.textcnn import TextCNN
from model_definitions.textcnnattn import TextCnnAttention
from model_definitions.emb import EmbeddingBagModel
from model_definitions.bilstmattn import BiLSTMAttention


# 모델 레지스트리: 모델 이름 -> 모델 클래스
MODEL_REGISTRY = {
    "bilstm": BiLSTM,
    "bilstmj": BiLSTM,
    "cnnlstm" : CnnBiLSTM,
    "cnnlstmattn" : CnnBiLSTMAttention,
    "textcnn" : TextCNN,
    "textcnnattn": TextCnnAttention,
    "emb": EmbeddingBagModel,
    "bilstmattn": BiLSTMAttention
}

__all__ = ["MODEL_REGISTRY", "CnnBiLSTM", "BiLSTM", "CnnBiLSTMAttention", "TextCNN", "TextCnnAttention", "EmbeddingBagModel", "BiLSTMAttention"]

