# Light-ResKAN 多数据集网页版

这是一个可直接部署到 GitHub Pages 的纯静态网页演示。前端使用 ONNX Runtime Web 加载内嵌的 Light-ResKAN ONNX 权重，支持 FUSAR、MSTAR、SAR-ACD 三组样例切换、自定义图片上传、浏览器端推理和前三类结果展示。

## 目录结构

- `index.html`：页面结构、单屏缩放逻辑、响应式切换逻辑
- `styles.css`：双栏布局、样例库、结果区和移动端适配样式
- `app.js`：前端推理逻辑、图片预处理、样例切换、上传、结果渲染
- `assets/samples-manifest.js`：三组样例的清单配置
- `assets/model/model-data.js`：Base64 内嵌模型权重
- `vendor/`：ONNX Runtime Web 运行时与 Wasm 资源
- `.nojekyll`：用于 GitHub Pages 静态托管

## 本地运行

直接双击 HTML 可能因为浏览器安全策略导致模型或 Wasm 资源无法加载，建议本地启动静态服务。

Windows 下可直接双击 `launch-local-demo.cmd`，会自动启动本地静态服务并打开浏览器。

### 方法一：Python

在当前目录执行：

```bash
python -m http.server 8080
```

然后访问：

```text
http://127.0.0.1:8080
```

### 方法二：VS Code Live Server

1. 安装 Live Server 扩展。
2. 右键 `index.html`。
3. 选择 `Open with Live Server`。

## GitHub 部署指南

### 方案一：部署到仓库根目录

1. 新建一个 GitHub 仓库。
2. 把 `light-reskan-web` 文件夹里的全部内容上传到仓库根目录。
3. 进入 GitHub 仓库页面。
4. 打开 `Settings`。
5. 进入 `Pages`。
6. 在 `Build and deployment` 中选择：
   - `Source`: `Deploy from a branch`
   - `Branch`: `main`
   - `Folder`: `/ (root)`
7. 保存后等待 GitHub Pages 构建完成。
8. 构建完成后，访问 GitHub 提供的页面链接即可。

### 方案二：部署到已有仓库的子目录

1. 把当前目录内容放到已有仓库中，例如放在 `docs/` 下。
2. 进入 GitHub 仓库的 `Settings > Pages`。
3. 选择：
   - `Source`: `Deploy from a branch`
   - `Branch`: `main`
   - `Folder`: `/docs`
4. 保存并等待构建完成。

## 页面功能说明

- 支持 FUSAR、MSTAR、SAR-ACD 三个数据集切换。
- 支持点击样例手动选择和“随机选择一张”。
- 支持上传自己的图片进行分类。
- 每次运行后显示推理耗时和前三类置信度。
- 宽屏场景保持单屏缩放，窄屏场景自动切换为响应式布局。
- 页面展示模型信息：
  - 模型名字：Light-ResKAN
  - 参数：0.82M
  - 模型大小：2.41MB

## 当前模型说明

当前网页默认加载 `assets/model/model-data.js` 中内嵌的模型权重数据，并通过 `vendor/ort.wasm.min.js` 在浏览器端完成推理。

## 注意事项

- GitHub Pages 是静态托管，不能运行 Python 或 PyTorch，因此这里使用的是前端 ONNX 推理。
- 首次打开页面时会先加载模型和 WebAssembly 运行时，耗时会略高于后续推理。
- 上传图片时，前端会自动按训练时的输入尺寸与归一化方式进行预处理。
- 结果区默认只展示前三类预测，避免在较矮窗口中把整个页面撑出可视区。
