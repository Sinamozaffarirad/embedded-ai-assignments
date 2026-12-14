import torch


def pack_int4(weights: torch.Tensor) -> bytes:
    w = weights.detach().cpu().reshape(-1)
    if w.is_complex() or (w.is_floating_point() and not torch.equal(w, w.round())):
        raise ValueError("Expected integer weights")
    if w.dtype in (torch.uint16, torch.uint32, torch.uint64):
        w = w.double()
    if w.numel() and not (-8 <= w.min().item() and w.max().item() <= 7):
        raise ValueError("INT4 weights must be in [-8, 7]")
    nibbles = w.to(torch.uint8) & 15
    packed = nibbles[::2].clone()
    packed[:w.numel() // 2] |= nibbles[1::2] << 4
    return packed.numpy().tobytes()


def unpack_int4(packed: bytes, num_weights: int) -> torch.Tensor:
    if not isinstance(packed, (bytes, bytearray)):
        raise TypeError("Expected bytes or bytearray")
    if type(num_weights) is not int or num_weights < 0 or len(packed) != (num_weights + 1) // 2:
        raise ValueError("Invalid byte count for INT4 tensor")
    if num_weights % 2 and packed[-1] >> 4:
        raise ValueError("Nonzero unused high nibble")
    if not packed:
        return torch.empty(0, dtype=torch.int8)
    data = torch.frombuffer(bytearray(packed), dtype=torch.uint8)
    w = torch.stack((data & 15, data >> 4), dim=1).flatten()[:num_weights]
    return (w ^ 8).to(torch.int8) - 8
