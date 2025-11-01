"""
Text augmentation functions applied on token ID tensors.
"""
from typing import Tuple

import torch


def apply_augmentation(
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    labels: torch.Tensor,
    # config.yaml에서 받을 파라미터들
    enable: bool = False,
    method: str = 'word_dropout',
    p: float = 0.1,
    unk_idx: int = 1, # <unk> 토큰의 ID (Vocab 확인 필요)
    pad_idx: int = 0, # <pad> 토큰의 ID
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    배치 텐서에 직접 데이터 증강을 적용합니다.
    현재 'word_dropout' (토큰 마스킹)을 지원합니다.
    """
    # config에서 enable: false 이면, 아무것도 하지 않고 반환
    if not enable or method != 'word_dropout' or p == 0:
        return inputs, lengths, labels

    # --- Word Dropout (Token Masking) ---
    
    # 1. (batch_size, max_len) 모양의 랜덤 확률 텐서 생성 (0~1 사이)
    prob_mask = torch.rand(inputs.shape, device=inputs.device, random_state=42)

    # 2. 패딩(padding) 영역은 증강(마스킹) 대상에서 제외
    # (batch_size, 1) < (batch_size, max_len)
    padding_mask = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths[:, None]

    # 3. <pad> 토큰(0)과 <unk> 토큰(1) 자신도 마스킹 대상에서 제외
    special_tokens_mask = (inputs != pad_idx) & (inputs != unk_idx)

    # 4. 최종 마스킹 대상 선정:
    #    (패딩이 아니어야 함) AND (특수 토큰이 아니어야 함) AND (랜덤 확률 p보다 낮아야 함)
    augmentation_mask = padding_mask & special_tokens_mask & (prob_mask < p)
    
    # 5. 원본 텐서를 복제(clone)한 뒤, 마스킹 대상의 ID를 <unk> ID로 변경
    inputs_aug = inputs.clone()
    inputs_aug[augmentation_mask] = unk_idx
    
    return inputs_aug, lengths, labels