"""Shared stage vocabulary and UMT5 pooling for the RobotWin experiment."""

STACK_STAGE_TEXTS = (
    "Pick up the red block.",
    "Place the red block at the center.",
    "Pick up the green block.",
    "Place the green block on the red block.",
)
STACK_STAGE_COMPLETION = (
    "The red block is lifted in a closed gripper.",
    "The red block is released and rests at the center.",
    "The green block is lifted in a closed gripper.",
    "The green block is released on top of the red block.",
)


def encode_stage_texts(tokenizer, encoder, texts):
    import torch

    device = next(encoder.parameters()).device
    inputs = tokenizer(list(texts), padding=True, truncation=True,
                       max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = encoder(**inputs).last_hidden_state.float()
        mask = inputs.attention_mask.unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
