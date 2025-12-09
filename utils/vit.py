from transformers import ViTModel

def cifar_vit():
    model = ViTModel.from_pretrained('models/vit',add_pooling_layer=False)
    return model
