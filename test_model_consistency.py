import os
import sys
import logging

# 切换到eye_fundus_web目录
os.chdir(os.path.join(os.path.abspath('.'), 'eye_fundus_web'))

# 配置Django环境
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'eye_fundus_web.settings')
import django
django.setup()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from eye_fundus_web.core.views import _run_ai_inference

# 测试图片路径
TEST_IMAGE_PATH = 'media\\fundus_uploads\\2026\\03\\11\\amd_fundus.JPG'  # 使用实际的测试图片路径

def test_model_consistency():
    """测试模型的一致性，确保同一张图片多次检测结果一致"""
    logging.info("开始测试模型一致性")
    
    if not os.path.exists(TEST_IMAGE_PATH):
        logging.error(f"测试图片不存在: {TEST_IMAGE_PATH}")
        return
    
    # 测试模型融合
    logging.info("测试模型融合")
    results = []
    for i in range(3):
        logging.info(f"第 {i+1} 次检测")
        result = _run_ai_inference(TEST_IMAGE_PATH, model_type="ensemble")
        results.append(result)
        logging.info(f"结果: {result}")
    
    # 检查结果是否一致
    if all(r.get('mode') == 'model' for r in results):
        # 检查labels是否一致
        labels_consistent = all(r['labels'] == results[0]['labels'] for r in results)
        # 检查probs是否接近（允许微小的数值差异）
        probs_consistent = True
        if results[0]['probs']:
            for r in results[1:]:
                for p1, p2 in zip(results[0]['probs'], r['probs']):
                    if abs(p1 - p2) > 0.001:  # 允许0.1%的误差
                        probs_consistent = False
                        break
                if not probs_consistent:
                    break
        
        if labels_consistent and probs_consistent:
            logging.info("模型融合结果一致")
        else:
            logging.error("模型融合结果不一致")
            for i, r in enumerate(results):
                logging.error(f"第 {i+1} 次结果: {r}")
    else:
        logging.error("模型加载失败，无法测试一致性")
        for i, r in enumerate(results):
            logging.error(f"第 {i+1} 次结果: {r}")
    
    # 测试DR分级
    logging.info("测试DR分级")
    dr_results = []
    for i in range(3):
        logging.info(f"第 {i+1} 次检测")
        result = _run_ai_inference(TEST_IMAGE_PATH, model_type="dr_grading")
        dr_results.append(result)
        logging.info(f"结果: {result}")
    
    # 检查结果是否一致
    if all(r.get('mode') == 'model' for r in dr_results):
        # 检查labels是否一致
        dr_labels_consistent = all(r['labels'] == dr_results[0]['labels'] for r in dr_results)
        
        if dr_labels_consistent:
            logging.info("DR分级结果一致")
        else:
            logging.error("DR分级结果不一致")
            for i, r in enumerate(dr_results):
                logging.error(f"第 {i+1} 次结果: {r}")
    else:
        logging.error("DR分级模型加载失败，无法测试一致性")
        for i, r in enumerate(dr_results):
            logging.error(f"第 {i+1} 次结果: {r}")
    
    # 测试AMD分级
    logging.info("测试AMD分级")
    amd_results = []
    for i in range(3):
        logging.info(f"第 {i+1} 次检测")
        result = _run_ai_inference(TEST_IMAGE_PATH, model_type="amd_grading")
        amd_results.append(result)
        logging.info(f"结果: {result}")
    
    # 检查结果是否一致
    if all(r.get('mode') == 'model' for r in amd_results):
        # 检查labels是否一致
        amd_labels_consistent = all(r['labels'] == amd_results[0]['labels'] for r in amd_results)
        
        if amd_labels_consistent:
            logging.info("AMD分级结果一致")
        else:
            logging.error("AMD分级结果不一致")
            for i, r in enumerate(amd_results):
                logging.error(f"第 {i+1} 次结果: {r}")
    else:
        logging.error("AMD分级模型加载失败，无法测试一致性")
        for i, r in enumerate(amd_results):
            logging.error(f"第 {i+1} 次结果: {r}")

if __name__ == "__main__":
    test_model_consistency()
