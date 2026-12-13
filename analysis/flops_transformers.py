"""Multiply-accumulate operations of ViT-B/16 and Swin-Tiny for one 224 x 224 image,
counted layer by layer including the self-attention products.

    python analysis/flops_transformers.py

thop does not count the query-key and attention-value matrix products of the attention
layers, so these two models are counted here. FLOPs are reported as 2 x MACs.
"""


def vit_b16(tokens=197, width=768, depth=12, mlp=3072, heads=12, patches=196, patch=16):
    head_dim = width // heads
    macs = patches * width * (3 * patch * patch)                      # patch embedding
    per_block = (tokens * width * 3 * width                           # q, k, v projections
                 + 2 * heads * tokens * tokens * head_dim              # q k^T and attention x v
                 + tokens * width * width                              # output projection
                 + 2 * tokens * width * mlp)                           # feed-forward
    macs += depth * per_block
    macs += width * 1000                                               # classification head
    return macs


def swin_tiny(window=7, embed=96, depths=(2, 2, 6, 2), mlp_ratio=4, patch=4, image=224):
    tokens = [(image // patch // 2 ** i) ** 2 for i in range(4)]       # 3136, 784, 196, 49
    widths = [embed * 2 ** i for i in range(4)]                        # 96, 192, 384, 768
    macs = tokens[0] * embed * (3 * patch * patch)                     # patch embedding
    for n, c, d in zip(tokens, widths, depths):
        per_block = (n * c * 3 * c                                     # q, k, v projections
                     + 2 * n * window * window * c                     # attention inside 7x7 windows
                     + n * c * c                                       # output projection
                     + 2 * n * c * mlp_ratio * c)                      # feed-forward
        macs += d * per_block
    for i in range(3):                                                 # patch merging
        macs += tokens[i + 1] * 4 * widths[i] * 2 * widths[i]
    macs += widths[-1] * 1000
    return macs


if __name__ == "__main__":
    for name, macs in (("ViT-B/16", vit_b16()), ("Swin-Tiny", swin_tiny())):
        print(f"{name:10s} {macs / 1e9:6.2f} G MACs   {2 * macs / 1e9:6.2f} G FLOPs")
