import timm

def vit_large_patch16(pretrained=False, **kwargs):
    """
    使用 timm 的 ViT-large 模型
    """
    model = timm.create_model('vit_large_patch16_224', pretrained=pretrained, **kwargs)
    return model