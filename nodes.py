import os
import numpy as np
import torch

import google.generativeai as genai
from google.generativeai import GenerativeModel
from PIL import Image
from io import BytesIO


class GeminiSmartAPI:
    """Gemini 智能图像生成节点 - 自动选择 T2I 或图像编辑"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "image": ("IMAGE", {"default": None}),
                "api_key": ("STRING", {"default": "", "placeholder": "Gemini API Key"}),
                "model": ("STRING", {"default": "gemini-2.0-flash-exp", "options": ["gemini-2.0-flash-exp", "gemini-1.5-flash", "gemini-1.5-pro"]}),
                "timeout": ("INT", {"default": 120, "min": 30, "max": 600, "step": 10}),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "smart_generate"
    CATEGORY = "image generation"
    
    def smart_generate(self, prompt, width, height, num_images, image=None, api_key="", model="gemini-2.0-flash-exp", timeout=120):
        try:
            # 设置API密钥
            if api_key:
                genai.configure(api_key=api_key)
            else:
                # 尝试从环境变量获取
                env_api_key = os.getenv('GEMINI_API_KEY')
                if env_api_key:
                    genai.configure(api_key=env_api_key)
                else:
                    raise Exception("Gemini API Key 未设置，请在参数中提供或设置 GEMINI_API_KEY 环境变量")
            
            # 检查是否有输入图像
            if image is not None:
                # 有图像，使用图像编辑模式
                return self._generate_image_edit(prompt, width, height, num_images, image, model, timeout)
            else:
                # 没有图像，使用T2I模式
                return self._generate_t2i(prompt, width, height, num_images, model, timeout)
                
        except Exception as e:
            error_msg = f"Gemini 智能生成失败: {str(e)}"
            print(error_msg)
            raise Exception(error_msg)
    
    def _generate_t2i(self, prompt, width, height, num_images, model, timeout):
        """T2I 生成方法"""
        try:
            print(f"使用 Gemini T2I 模式生成图片...")
            
            # 创建Gemini模型实例
            gemini_model = GenerativeModel(model)
            
            # 并行生成多张图片
            all_images = []
            import concurrent.futures
            import time
            
            def generate_single_t2i(image_index):
                try:
                    # 为每张图片生成不同的提示词变体
                    current_prompt = self._generate_prompt_variant(prompt, image_index)
                    
                    # 调用Gemini API
                    response = gemini_model.generate_content(
                        contents=[current_prompt],
                        generation_config={
                            "temperature": 0.7 + (image_index * 0.1),  # 增加多样性
                            "top_p": 0.9,
                            "top_k": 40,
                        }
                    )
                    
                    # 检查响应
                    if not response.candidates or not response.candidates[0].content.parts:
                        raise Exception("API 响应无效")
                    
                    # 获取生成的图像
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data is not None:
                            # 创建图像
                            image_data = part.inline_data.data
                            pil_image = Image.open(BytesIO(image_data))
                            
                            # 确保图像是 RGB 模式
                            if pil_image.mode != 'RGB':
                                pil_image = pil_image.convert('RGB')
                            
                            # 调整图像尺寸
                            if pil_image.size != (width, height):
                                pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
                            
                            # 转换为 ComfyUI 图像格式
                            image_array = np.array(pil_image).astype(np.float32) / 255.0
                            return image_array
                    
                    # 如果没有找到图像，返回错误图像
                    raise Exception("响应中未找到图像数据")
                    
                except Exception as e:
                    print(f"生成第 {image_index + 1} 张图片失败: {str(e)}")
                    # 返回错误图像
                    error_image = np.zeros((height, width, 3), dtype=np.float32)
                    error_image[:, :, 0] = 1.0  # 红色背景表示错误
                    return error_image
            
            # 使用线程池并行执行
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_images, 2)) as executor:
                future_to_index = {executor.submit(generate_single_t2i, i): i for i in range(num_images)}
                
                for future in concurrent.futures.as_completed(future_to_index):
                    image_array = future.result()
                    all_images.append(image_array)
            
            # 将所有图片合并为一个批次
            if all_images:
                # 确保所有图片都有相同的形状
                first_image = all_images[0]
                for i, img in enumerate(all_images):
                    if img.shape != first_image.shape:
                        temp_img = Image.fromarray((img * 255).astype(np.uint8))
                        temp_img = temp_img.resize((first_image.shape[1], first_image.shape[0]))
                        all_images[i] = np.array(temp_img).astype(np.float32) / 255.0
                
                # 堆叠所有图片
                batch_images = np.stack(all_images, axis=0)
                
                # 转换为 PyTorch 张量
                image_tensor = torch.from_numpy(batch_images)
                
                # 构建信息字符串
                info = f"Gemini T2I 生成成功！共 {len(all_images)} 张图片，尺寸: {width}x{height}, 模型: {model}"
                
                return (image_tensor, info)
            else:
                raise Exception("没有成功生成任何图片")
                
        except Exception as e:
            raise Exception(f"Gemini T2I 生成失败: {str(e)}")
    
    def _generate_image_edit(self, prompt, width, height, num_images, image, model, timeout):
        """图像编辑生成方法"""
        try:
            print(f"使用 Gemini 图像编辑模式生成图片...")
            
            # 将 ComfyUI 图像转换为 PIL Image
            if isinstance(image, torch.Tensor):
                # 如果是批次图像，取第一张
                if len(image.shape) == 4:
                    input_image = image[0]
                else:
                    input_image = image
                # 转换为 numpy 数组
                image_array = input_image.cpu().numpy()
                # 转换为 0-255 范围
                image_array = (image_array * 255).astype(np.uint8)
                # 创建 PIL Image
                pil_image = Image.fromarray(image_array)
            else:
                pil_image = image
            
            # 确保图像是 RGB 模式
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # 调整图像尺寸以匹配目标尺寸
            if pil_image.size != (width, height):
                pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
            
            # 创建Gemini模型实例
            gemini_model = GenerativeModel(model)
            
            # 并行生成多张图片
            all_images = []
            import concurrent.futures
            import time
            
            def generate_single_image_edit(image_index):
                try:
                    # 为每张图片生成不同的提示词变体
                    current_prompt = self._generate_prompt_variant(prompt, image_index)
                    
                    # 调用Gemini API进行图像编辑
                    response = gemini_model.generate_content(
                        contents=[current_prompt, pil_image],
                        generation_config={
                            "temperature": 0.7 + (image_index * 0.1),  # 增加多样性
                            "top_p": 0.9,
                            "top_k": 40,
                        }
                    )
                    
                    # 检查响应
                    if not response.candidates or not response.candidates[0].content.parts:
                        raise Exception("API 响应无效")
                    
                    # 获取生成的图像
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data is not None:
                            # 创建图像
                            image_data = part.inline_data.data
                            result_image = Image.open(BytesIO(image_data))
                            
                            # 确保图像是 RGB 模式
                            if result_image.mode != 'RGB':
                                result_image = result_image.convert('RGB')
                            
                            # 转换为 ComfyUI 图像格式
                            result_array = np.array(result_image).astype(np.float32) / 255.0
                            return result_array
                    
                    # 如果没有找到图像，返回错误图像
                    raise Exception("响应中未找到图像数据")
                    
                except Exception as e:
                    print(f"生成第 {image_index + 1} 张图片失败: {str(e)}")
                    # 返回错误图像
                    error_image = np.zeros((height, width, 3), dtype=np.float32)
                    error_image[:, :, 0] = 1.0  # 红色背景表示错误
                    return error_image
            
            # 使用线程池并行执行
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_images, 2)) as executor:
                future_to_index = {executor.submit(generate_single_image_edit, i): i for i in range(num_images)}
                
                for future in concurrent.futures.as_completed(future_to_index):
                    image_array = future.result()
                    all_images.append(image_array)
            
            # 将所有图片合并为一个批次
            if all_images:
                # 确保所有图片都有相同的形状
                first_image = all_images[0]
                for i, img in enumerate(all_images):
                    if img.shape != first_image.shape:
                        temp_img = Image.fromarray((img * 255).astype(np.uint8))
                        temp_img = temp_img.resize((first_image.shape[1], first_image.shape[0]))
                        all_images[i] = np.array(temp_img).astype(np.float32) / 255.0
                
                # 堆叠所有图片
                batch_images = np.stack(all_images, axis=0)
                
                # 转换为 PyTorch 张量
                result_tensor = torch.from_numpy(batch_images)
                
                # 构建信息字符串
                info = f"Gemini 图像编辑成功！共 {len(all_images)} 张图片，尺寸: {width}x{height}, 模型: {model}"
                
                return (result_tensor, info)
            else:
                raise Exception("没有成功生成任何图片")
                
        except Exception as e:
            raise Exception(f"Gemini 图像编辑失败: {str(e)}")
    
    def _generate_prompt_variant(self, base_prompt, index):
        """生成提示词变体以增加多样性"""
        if index == 0:
            return base_prompt
        
        # 添加一些变化
        variations = [
            f"{base_prompt} with enhanced lighting",
            f"{base_prompt} in a different style",
            f"{base_prompt} with artistic interpretation",
            f"{base_prompt} with creative elements"
        ]
        
        return variations[index % len(variations)]


class OpenAIStyleSmartAPI:
    """OpenAI 风格智能图像生成节点 - 使用 chat/completions 接口"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "Create a picture of a nano banana dish in a fancy restaurant with a modern theme", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "base_url": ("STRING", {"default": "https://api.openai.com/v1", "placeholder": "API Base URL"}),
                "api_key": ("STRING", {"default": "", "placeholder": "API Key"}),
            },
            "optional": {
                "image": ("IMAGE", {"default": None}),
                "model": ("STRING", {"default": "gpt-4o", "options": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]}),
                "timeout": ("INT", {"default": 120, "min": 30, "max": 600, "step": 10}),
                "system_prompt": ("STRING", {"default": "You are an AI image generation assistant. Generate images based on user prompts.", "multiline": True}),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "smart_generate"
    CATEGORY = "image generation"
    
    def smart_generate(self, prompt, width, height, num_images, base_url, api_key, image=None, model="gpt-4o", timeout=120, system_prompt="You are an AI image generation assistant. Generate images based on user prompts."):
        try:
            # 检查必要参数
            if not api_key:
                raise Exception("API Key 未设置，请在参数中提供")
            if not base_url:
                raise Exception("Base URL 未设置，请在参数中提供")
            
            # 检查是否有输入图像
            if image is not None:
                # 有图像，使用图像编辑模式
                return self._generate_image_edit(prompt, width, height, num_images, base_url, api_key, image, model, timeout, system_prompt)
            else:
                # 没有图像，使用T2I模式
                return self._generate_t2i(prompt, width, height, num_images, base_url, api_key, model, timeout, system_prompt)
                
        except Exception as e:
            error_msg = f"OpenAI 风格智能生成失败: {str(e)}"
            print(error_msg)
            raise Exception(error_msg)
    
    def _generate_t2i(self, prompt, width, height, num_images, base_url, api_key, model, timeout, system_prompt):
        """T2I 生成方法"""
        try:
            print(f"使用 OpenAI 风格 T2I 模式生成图片...")
            
            # 并行生成多张图片
            all_images = []
            import concurrent.futures
            import openai
            import base64
            import io
            
            def generate_single_t2i(image_index):
                try:
                    # 为每张图片生成不同的提示词变体
                    current_prompt = self._generate_prompt_variant(prompt, image_index)
                    
                    # 配置 OpenAI 客户端
                    openai.api_key = api_key
                    openai.base_url = base_url
                    
                    # 构造 messages
                    messages = [
                        {
                            "role": "system",
                            "content": f"{system_prompt} Generate an image with dimensions {width}x{height} pixels."
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Please generate an image based on this prompt: {current_prompt}. The image should be {width}x{height} pixels."
                                }
                            ]
                        }
                    ]
                    
                    # 调用 OpenAI API
                    completion = openai.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=1000,
                        temperature=0.7 + (image_index * 0.1),  # 增加多样性
                        timeout=timeout
                    )
                    
                    # print(f"API 响应: {completion}")
                    # 解析响应
                    if completion.choices and len(completion.choices) > 0:
                        response_content = completion.choices[0].message.content
                        
                        # 检查是否包含图像数据
                        if hasattr(completion.choices[0].message, 'content') and isinstance(response_content, list):
                            # 如果响应包含图像数据
                            for content_item in response_content:
                                if content_item.get('type') == 'image_url':
                                    image_url = content_item['image_url']['url']
                                    
                                    # 判断是 base64 还是 URL
                                    if image_url.startswith('data:image/'):
                                        # 处理 base64 图像数据
                                        try:
                                            # 提取 base64 数据
                                            base64_data = image_url.split(',')[1]
                                            image_data = base64.b64decode(base64_data)
                                            
                                            # 创建PIL图像
                                            pil_image = Image.open(io.BytesIO(image_data))
                                            
                                            # 确保图像是 RGB 模式
                                            if pil_image.mode != 'RGB':
                                                pil_image = pil_image.convert('RGB')
                                            
                                            # 调整图像尺寸
                                            if pil_image.size != (width, height):
                                                pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
                                            
                                            # 转换为 ComfyUI 图像格式
                                            image_array = np.array(pil_image).astype(np.float32) / 255.0
                                            return image_array
                                            
                                        except Exception as e:
                                            print(f"解析 base64 图像失败: {str(e)}")
                                            raise Exception(f"解析 base64 图像失败: {str(e)}")
                                    
                                    else:
                                        # 处理 URL 图像数据
                                        try:
                                            # 下载图像
                                            import requests
                                            image_response = requests.get(image_url, timeout=timeout)
                                            if image_response.status_code != 200:
                                                raise Exception(f"下载图像失败: HTTP {image_response.status_code}")
                                            
                                            # 创建PIL图像
                                            pil_image = Image.open(io.BytesIO(image_response.content))
                                            
                                            # 确保图像是 RGB 模式
                                            if pil_image.mode != 'RGB':
                                                pil_image = pil_image.convert('RGB')
                                            
                                            # 调整图像尺寸
                                            if pil_image.size != (width, height):
                                                pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
                                            
                                            # 转换为 ComfyUI 图像格式
                                            image_array = np.array(pil_image).astype(np.float32) / 255.0
                                            return image_array
                                            
                                        except Exception as e:
                                            print(f"下载图像失败: {str(e)}")
                                            raise Exception(f"下载图像失败: {str(e)}")
                        
                        # 如果没有图像数据，尝试从文本中解析图像信息
                        # 这里可以添加自定义的图像生成逻辑
                        print(f"API 响应: {response_content}")
                        raise Exception("响应中未找到图像数据，请检查模型是否支持图像生成")
                    else:
                        raise Exception("API 响应无效")
                    
                except Exception as e:
                    print(f"生成第 {image_index + 1} 张图片失败: {str(e)}")
                    # 返回错误图像
                    error_image = np.zeros((height, width, 3), dtype=np.float32)
                    error_image[:, :, 0] = 1.0  # 红色背景表示错误
                    return error_image
            
            # 使用线程池并行执行
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_images, 2)) as executor:
                future_to_index = {executor.submit(generate_single_t2i, i): i for i in range(num_images)}
                
                for future in concurrent.futures.as_completed(future_to_index):
                    image_array = future.result()
                    all_images.append(image_array)
            
            # 将所有图片合并为一个批次
            if all_images:
                # 确保所有图片都有相同的形状
                first_image = all_images[0]
                for i, img in enumerate(all_images):
                    if img.shape != first_image.shape:
                        temp_img = Image.fromarray((img * 255).astype(np.uint8))
                        temp_img = temp_img.resize((first_image.shape[1], first_image.shape[0]))
                        all_images[i] = np.array(temp_img).astype(np.float32) / 255.0
                
                # 堆叠所有图片
                batch_images = np.stack(all_images, axis=0)
                
                # 转换为 PyTorch 张量
                image_tensor = torch.from_numpy(batch_images)
                
                # 构建信息字符串
                info = f"OpenAI 风格 T2I 生成成功！共 {len(all_images)} 张图片，尺寸: {width}x{height}, 模型: {model}"
                
                return (image_tensor, info)
            else:
                raise Exception("没有成功生成任何图片")
                
        except Exception as e:
            raise Exception(f"OpenAI 风格 T2I 生成失败: {str(e)}")
    
    def _generate_image_edit(self, prompt, width, height, num_images, base_url, api_key, image, model, timeout, system_prompt):
        """图像编辑生成方法"""
        try:
            print(f"使用 OpenAI 风格图像编辑模式生成图片...")
            
            # 将 ComfyUI 图像转换为 PIL Image
            if isinstance(image, torch.Tensor):
                # 如果是批次图像，取第一张
                if len(image.shape) == 4:
                    input_image = image[0]
                else:
                    input_image = image
                # 转换为 numpy 数组
                image_array = input_image.cpu().numpy()
                # 转换为 0-255 范围
                image_array = (image_array * 255).astype(np.uint8)
                # 创建 PIL Image
                pil_image = Image.fromarray(image_array)
            else:
                pil_image = image
            
            # 确保图像是 RGB 模式
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # 调整图像尺寸以匹配目标尺寸
            if pil_image.size != (width, height):
                pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
            
            # 并行生成多张图片
            all_images = []
            import concurrent.futures
            import openai
            import base64
            import io
            
            def generate_single_image_edit(image_index):
                try:
                    # 为每张图片生成不同的提示词变体
                    current_prompt = self._generate_prompt_variant(prompt, image_index)
                    
                    # 将图像转换为base64
                    buffer = io.BytesIO()
                    pil_image.save(buffer, format='PNG')
                    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                    
                    # 配置 OpenAI 客户端
                    openai.api_key = api_key
                    openai.base_url = base_url
                    
                    # 构造 messages
                    messages = [
                        {
                            "role": "system",
                            "content": f"{system_prompt} Edit the provided image based on user prompts. Generate an image with dimensions {width}x{height} pixels."
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Please edit this image based on this prompt: {current_prompt}. The result should be {width}x{height} pixels."
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_base64}"
                                    }
                                }
                            ]
                        }
                    ]
                    
                    # 调用 OpenAI API
                    completion = openai.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=1000,
                        temperature=0.7 + (image_index * 0.1),  # 增加多样性
                        timeout=timeout
                    )
                    # print(f"API 响应: {completion}")
                    
                    # 解析响应
                    if completion.choices and len(completion.choices) > 0:
                        response_content = completion.choices[0].message.content
                        
                        # 检查是否包含图像数据
                        if hasattr(completion.choices[0].message, 'content') and isinstance(response_content, list):
                            # 如果响应包含图像数据
                            for content_item in response_content:
                                if content_item.get('type') == 'image_url':
                                    image_url = content_item['image_url']['url']
                                    
                                    # 判断是 base64 还是 URL
                                    if image_url.startswith('data:image/'):
                                        # 处理 base64 图像数据
                                        try:
                                            # 提取 base64 数据
                                            base64_data = image_url.split(',')[1]
                                            image_data = base64.b64decode(base64_data)
                                            
                                            # 创建PIL图像
                                            result_image = Image.open(io.BytesIO(image_data))
                                            
                                            # 确保图像是 RGB 模式
                                            if result_image.mode != 'RGB':
                                                result_image = result_image.convert('RGB')
                                            
                                            # 转换为 ComfyUI 图像格式
                                            result_array = np.array(result_image).astype(np.float32) / 255.0
                                            return result_array
                                            
                                        except Exception as e:
                                            print(f"解析 base64 图像失败: {str(e)}")
                                            raise Exception(f"解析 base64 图像失败: {str(e)}")
                                    
                                    else:
                                        # 处理 URL 图像数据
                                        try:
                                            # 下载图像
                                            import requests
                                            image_response = requests.get(image_url, timeout=timeout)
                                            if image_response.status_code != 200:
                                                raise Exception(f"下载图像失败: HTTP {image_response.status_code}")
                                            
                                            # 创建PIL图像
                                            result_image = Image.open(io.BytesIO(image_response.content))
                                            
                                            # 确保图像是 RGB 模式
                                            if result_image.mode != 'RGB':
                                                result_image = result_image.convert('RGB')
                                            
                                            # 转换为 ComfyUI 图像格式
                                            result_array = np.array(result_image).astype(np.float32) / 255.0
                                            return result_array
                                            
                                        except Exception as e:
                                            print(f"下载图像失败: {str(e)}")
                                            raise Exception(f"下载图像失败: {str(e)}")
                        
                        # 如果没有图像数据，尝试从文本中解析图像信息
                        print(f"API 响应: {response_content}")
                        raise Exception("响应中未找到图像数据，请检查模型是否支持图像编辑")
                    else:
                        raise Exception("API 响应无效")
                    
                except Exception as e:
                    print(f"生成第 {image_index + 1} 张图片失败: {str(e)}")
                    # 返回错误图像
                    error_image = np.zeros((height, width, 3), dtype=np.float32)
                    error_image[:, :, 0] = 1.0  # 红色背景表示错误
                    return error_image
            
            # 使用线程池并行执行
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_images, 2)) as executor:
                future_to_index = {executor.submit(generate_single_image_edit, i): i for i in range(num_images)}
                
                for future in concurrent.futures.as_completed(future_to_index):
                    image_array = future.result()
                    all_images.append(image_array)
            
            # 将所有图片合并为一个批次
            if all_images:
                # 确保所有图片都有相同的形状
                first_image = all_images[0]
                for i, img in enumerate(all_images):
                    if img.shape != first_image.shape:
                        temp_img = Image.fromarray((img * 255).astype(np.uint8))
                        temp_img = temp_img.resize((first_image.shape[1], first_image.shape[0]))
                        all_images[i] = np.array(temp_img).astype(np.float32) / 255.0
                
                # 堆叠所有图片
                batch_images = np.stack(all_images, axis=0)
                
                # 转换为 PyTorch 张量
                result_tensor = torch.from_numpy(batch_images)
                
                # 构建信息字符串
                info = f"OpenAI 风格图像编辑成功！共 {len(all_images)} 张图片，尺寸: {width}x{height}, 模型: {model}"
                
                return (result_tensor, info)
            else:
                raise Exception("没有成功生成任何图片")
                
        except Exception as e:
            raise Exception(f"OpenAI 风格图像编辑失败: {str(e)}")
    
    def _generate_prompt_variant(self, base_prompt, index):
        """生成提示词变体以增加多样性"""
        if index == 0:
            return base_prompt
        
        # 添加一些变化
        variations = [
            f"{base_prompt} with enhanced lighting",
            f"{base_prompt} in a different style",
            f"{base_prompt} with artistic interpretation",
            f"{base_prompt} with creative elements"
        ]
        
        return variations[index % len(variations)]


# 节点注册
NODE_CLASS_MAPPINGS = {
    "GeminiSmartAPI": GeminiSmartAPI,
    "OpenAIStyleSmartAPI": OpenAIStyleSmartAPI
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiSmartAPI": "Gemini 智能图片生成 API",
    "OpenAIStyleSmartAPI": "OpenAI 风格智能图片生成 API"
}
