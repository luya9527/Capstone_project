import sys
import os
import torch
from PIL import Image
from eye_fundus_web.diagnosis.utils.model_loader import get_fundus_bundle
from eye_fundus_web.diagnosis.utils.infer_utils import get_transforms, predict_fundus

# 测试双骨架模型
def test_twin_model():
    print("开始测试双骨架模型...")
    
    # 加载模型
    bundle = get_fundus_bundle(model_type="twin")
    
    if not bundle.ready:
        print(f"模型加载失败: {bundle.reason}")
        return False
    
    print("模型加载成功!")
    print(f"模型类型: {type(bundle.model).__name__}")
    print(f"设备: {bundle.device}")
    
    # 创建一个随机输入进行测试
    print("\n测试模型推理...")
    dummy_input = torch.randn(1, 3, 224, 224).to(bundle.device)
    
    # 检查模型是否使用半精度
    if next(bundle.model.parameters()).dtype == torch.float16:
        dummy_input = dummy_input.half()
    
    # 执行推理
    with torch.no_grad():
        output = bundle.model(dummy_input, center_ids=None)
    
    print(f"模型输出形状: {output.shape}")
    print(f"模型输出值: {output.cpu().numpy()}")
    
    # 检查输出是否正常
    has_nan = torch.isnan(output).any()
    has_inf = torch.isinf(output).any()
    
    if has_nan:
        print("模型输出包含NaN!")
        return False
    if has_inf:
        print("模型输出包含Inf!")
        return False
    
    print("模型推理正常!")
    
    # 测试完整的预测流程
    print("\n测试完整预测流程...")
    
    # 创建一个虚拟图像
    dummy_image = Image.new('RGB', (224, 224), color='white')
    
    # 预处理图像
    transform = get_transforms(is_train=False)
    img_tensor = transform(dummy_image).unsqueeze(0).to(bundle.device)
    
    # 执行预测
    pred_prob, top_labels = predict_fundus(bundle.model, img_tensor, 0, 0)
    
    print(f"预测概率: {pred_prob}")
    print(f"预测概率和: {sum(pred_prob)}")
    print(f"概率最高的前三个疾病: {top_labels}")
    
    # 检查概率是否在合理范围内
    if any(p < 0 or p > 1 for p in pred_prob):
        print("预测概率不在合理范围内!")
        return False
    
    print("完整预测流程测试通过!")
    return True

if __name__ == "__main__":
    # 添加项目根目录到Python路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    success = test_twin_model()
    if success:
        print("\n双骨架模型测试通过!")
    else:
        print("\n双骨架模型测试失败!")
        sys.exit(1)