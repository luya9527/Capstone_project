# diagnosis/views.py
from __future__ import annotations

import os
import uuid
from PIL import Image

from django.http import JsonResponse
from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile

from .utils.model_loader import BASE_DIR, get_transform, ensemble_predict, grading_predict
from .utils.preprocess import preprocess_image

# 图片上传页面
@login_required
def upload_page(request):
    return render(request, 'diagnosis/upload.html')

# 处理上传和推理
@login_required
def fundus_diagnosis(request):
    if request.method == 'POST' and request.FILES.get('fundus_img'):
        try:
            # 1. 获取上传文件
            img_file = request.FILES['fundus_img']
            # 校验文件类型（content_type + 文件扩展名 + 文件内容验证）
            allowed_content_types = ('image/jpeg', 'image/png')
            allowed_extensions = ('.jpg', '.jpeg', '.png')
            if img_file.content_type not in allowed_content_types:
                return JsonResponse({'status': 'error', 'msg': '仅支持jpg/jpeg/png格式图片'})
            if not img_file.name.lower().endswith(allowed_extensions):
                return JsonResponse({'status': 'error', 'msg': '仅支持jpg/jpeg/png格式图片'})
            
            # 2. 使用 UUID 生成安全文件名，并保存图片到 media 目录
            ext = os.path.splitext(img_file.name)[1].lower()
            safe_filename = f"{uuid.uuid4().hex}{ext}"
            save_path = os.path.join("fundus_images", safe_filename)
            full_path = default_storage.save(save_path, ContentFile(img_file.read()))
            img_save_path = default_storage.path(full_path)
            
            # 2a. 用 Pillow 验证文件确实是有效的图片（防止伪装扩展名绕过）
            try:
                with Image.open(img_save_path) as pil_img:
                    pil_img.verify()
            except Exception:
                default_storage.delete(full_path)
                return JsonResponse({'status': 'error', 'msg': '上传文件不是有效的图片'})
            
            # 重新打开用于后续处理（verify() 会关闭文件句柄）
            preprocessed_img = preprocess_image(img_save_path)
            
            # 3. 准备数据变换
            transform = get_transform(448)
            
            # 4. 多标签分类（模型融合）
            disease_labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
            disease_names = [
                "健康样本",
                "糖尿病视网膜病变(DR)",
                "年龄相关性黄斑变性(AMD)",
                "青光眼",
                "近视",
                "视网膜静脉阻塞(RVO)",
                "LASIK斑",
                "高血压视网膜病变",
                "其他疾病",
            ]
            
            ensemble_probs, error = ensemble_predict([preprocessed_img], transform)
            
            if error:
                return JsonResponse({'status': 'error', 'msg': f'模型加载失败: {error}'})
            
            # 5. 处理多标签分类结果
            pred_prob = ensemble_probs[0]
            disease_probs = list(zip(disease_names, pred_prob))
            disease_probs.sort(key=lambda x: x[1], reverse=True)
            top3_diseases = disease_probs[:3]
            top3_labels = [d[0] for d in top3_diseases]
            top3_probs = [round(float(d[1]), 4) for d in top3_diseases]
            
            # 6. DR和AMD分级检测
            dr_grade = None
            amd_grade = None
            dr_probs = None
            amd_probs = None
            
            # 检查是否检测到DR
            if pred_prob[disease_labels.index('DR')] > 0.5:
                dr_grade, dr_probs, dr_error = grading_predict('dr_grading', preprocessed_img, transform)
                if dr_error:
                    dr_grade = '无法分级'
            
            # 检查是否检测到AMD
            if pred_prob[disease_labels.index('AMD')] > 0.5:
                amd_grade, amd_probs, amd_error = grading_predict('amd_grading', preprocessed_img, transform)
                if amd_error:
                    amd_grade = '无法分级'
            
            # 7. 构建完整结果
            result = {
                'status': 'success',
                'img_url': f'/media/fundus_images/{safe_filename}',  # 图片访问URL
                'pred_label': top3_labels,
                'pred_prob': top3_probs,
                'model_type': 'ensemble',
                'detailed_results': {
                    'all_diseases': [{'name': d[0], 'prob': round(float(d[1]), 4)} for d in disease_probs],
                    'dr_grade': dr_grade,
                    'amd_grade': amd_grade,
                    'dr_probs': [round(float(p), 4) for p in dr_probs] if dr_probs is not None else None,
                    'amd_probs': [round(float(p), 4) for p in amd_probs] if amd_probs is not None else None
                }
            }
            
            # 8. 返回结果
            return JsonResponse(result)
        except Exception as e:
            return JsonResponse({'status': 'error', 'msg': str(e)})
    # GET请求返回上传页面
    return render(request, 'diagnosis/upload.html')