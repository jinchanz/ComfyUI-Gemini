# ComfyUI-Gemini Gemini 智能图像生成节点

这是一个 ComfyUI 自定义节点，集成了 Google Gemini 的智能图像生成和编辑功能，以及 OpenAI 风格的 API 接口。

## 功能特性

- **智能模式选择**: 自动根据输入决定使用 T2I 或图像编辑模式
- **T2I 模式**: 纯文本生成图像
- **图像编辑模式**: 基于输入图像进行编辑和生成
- **批量生成**: 支持一次生成 1-4 张图片，并行处理提高效率
- **智能提示词变体**: 自动生成提示词变体以增加多样性
- **灵活的模型选择**: 支持多种 Gemini 模型
- **OpenAI 风格接口**: 使用 chat/completions 接口，支持自定义 base_url

## 节点类型

### 1. Gemini 智能生成 API
- 使用 Google Gemini API
- 支持多种 Gemini 模型
- 环境变量配置 API 密钥

### 2. OpenAI 风格智能生成 API
- 使用 OpenAI Python 客户端库
- 通过 chat/completions 接口实现
- 支持自定义 base_url 和 api_key
- 支持 GPT-4o 等支持图像生成的模型
- 使用标准的 messages 格式构造请求

## 安装方法

1. 将此文件夹复制到 ComfyUI 的 `custom_nodes` 目录
2. 安装依赖包：
   ```bash
   pip install -r requirements.txt
   ```
3. 重启 ComfyUI

## 使用方法

### Gemini 节点使用

1. 在 ComfyUI 中添加 "Gemini 智能生成 API" 节点
2. 配置以下参数：

#### **必需参数**：
- **prompt**: 文本描述（支持多行）
- **width**: 图像宽度（512-2048，步长64）
- **height**: 图像高度（512-2048，步长64）
- **num_images**: 生成图片数量（1-4，支持并行处理）

#### **可选参数**：
- **image**: 输入图像（留空则使用T2I，有图像则使用图像编辑）
- **api_key**: Gemini API Key
- **model**: 模型版本选择
- **timeout**: 超时时间（30-600秒，默认120秒）

### OpenAI 风格节点使用

1. 在 ComfyUI 中添加 "OpenAI 风格智能生成 API" 节点
2. 配置以下参数：

#### **必需参数**：
- **prompt**: 文本描述（支持多行）
- **width**: 图像宽度（512-2048，步长64）
- **height**: 图像高度（512-2048，步长64）
- **num_images**: 生成图片数量（1-4，支持并行处理）
- **base_url**: API 基础 URL（如：https://api.openai.com/v1）
- **api_key**: API 密钥

#### **可选参数**：
- **image**: 输入图像（留空则使用T2I，有图像则使用图像编辑）
- **model**: 模型版本选择
- **timeout**: 超时时间（30-600秒，默认120秒）
- **system_prompt**: 系统提示词，用于指导 AI 行为

### 模式说明

#### **T2I 模式**：
- 当 `image` 参数为空时自动启用
- 纯文本生成图像
- 适合创意图像生成

#### **图像编辑模式**：
- 当 `image` 参数有值时自动启用
- 基于输入图像进行编辑
- 适合图像风格转换和编辑

### 模型选择

#### **Gemini 模型**：
- `gemini-2.0-flash-exp`: 最新版本，性能最佳
- `gemini-1.5-flash`: 稳定版本，速度快
- `gemini-1.5-pro`: 专业版本，质量高

#### **OpenAI 风格模型**：
- `gpt-4o`: 最新版本，支持图像生成和编辑
- `gpt-4o-mini`: 轻量版本，支持图像生成
- `gpt-4-turbo`: 稳定版本，支持图像生成
- `gpt-3.5-turbo`: 基础版本，部分支持图像功能

## API 密钥配置

### Gemini 节点：
1. **输入参数**：直接在节点的 `api_key` 字段中输入
2. **环境变量**：设置 `GEMINI_API_KEY` 环境变量

### OpenAI 风格节点：
1. **输入参数**：直接在节点的 `api_key` 和 `base_url` 字段中输入
2. **支持自定义 API 端点**：可以指向任何兼容 OpenAI API 格式的服务
3. **使用官方客户端库**：通过 `openai` Python 包进行 API 调用

## 技术实现

### OpenAI 风格节点的工作原理：

1. **配置客户端**：
   ```python
   openai.api_key = api_key
   openai.base_url = base_url
   ```

2. **构造 messages**：
   ```python
   messages = [
       {"role": "system", "content": system_prompt},
       {"role": "user", "content": [{"type": "text", "text": prompt}]}
   ]
   ```

3. **调用 API**：
   ```python
   completion = openai.chat.completions.create(
       model=model,
       messages=messages,
       max_tokens=1000,
       temperature=0.7
   )
   ```

4. **解析响应**：从 `completion.choices[0].message.content` 中提取图像数据

## 智能提示词变体

节点会自动为每张图片生成提示词变体，增加生成结果的多样性：

- 第1张：原始提示词
- 第2张：添加 "with enhanced lighting"
- 第3张：添加 "in a different style"
- 第4张：添加 "with artistic interpretation"

## 并行处理

- 使用线程池并行生成多张图片
- 最大并发数：2（避免API限流）
- 自动错误处理和容错

## 注意事项

- 确保网络连接正常，能够访问相应的 API 服务
- 建议在生产环境中使用环境变量配置 API 密钥
- 图像生成可能需要一些时间，请耐心等待
- 如果遇到错误，检查 API 密钥和 base_url 是否正确
- OpenAI 风格节点需要模型支持图像生成功能
- 使用 `chat/completions` 接口，确保模型支持多模态输入输出

## 故障排除

### 常见错误

1. **API Key 未设置**: 检查 API 密钥配置
2. **Base URL 错误**: 检查 API 端点地址
3. **网络连接失败**: 检查网络连接和防火墙设置
4. **模型不支持**: 确认选择的模型版本支持图像生成
5. **响应格式错误**: 检查 API 响应是否包含图像数据

### 调试建议

- 查看 ComfyUI 控制台输出的错误信息
- 检查 API 密钥和 base_url 是否正确
- 确认 API 服务状态
- 测试 API 端点是否可访问
- 验证模型是否支持图像生成功能
- 检查 API 响应格式

## 许可证

请遵循相应 API 服务的服务条款和 ComfyUI 的许可证要求。
