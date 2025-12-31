# V8 Prophet优化版本运行说明

## 问题说明

如果直接运行脚本时遇到 `ModuleNotFoundError`（找不到 pandas、prophet 等模块），这是因为系统使用了错误的 Python 解释器（`/Users/sunny/.local/bin/python3.13`），而不是安装了所需库的 miniconda Python。

## 解决方案

### 方法1：使用运行脚本（推荐）⭐

```bash
./run_v8.sh
```

### 方法2：明确指定 Python 解释器

```bash
/Users/sunny/miniconda3/bin/python3 src/fundamt_predict_model_v8_prophet_optimized.py
```

### 方法3：使用 python3 并确保 PATH 正确

如果 `which python3` 显示的是 miniconda 的路径，可以直接：

```bash
python3 src/fundamt_predict_model_v8_prophet_optimized.py
```

### 方法4：在 Cursor/VSCode 中运行

1. 在 Cursor 中打开文件
2. 点击右上角的运行按钮，或使用 `Cmd+Shift+P` → `Python: Run Python File in Terminal`
3. Cursor 会使用 `.vscode/settings.json` 中配置的 Python 解释器

## 验证 Python 环境

检查当前使用的 Python 和已安装的库：

```bash
# 检查 Python 路径
which python3

# 检查依赖是否安装（使用 miniconda 的 Python）
/Users/sunny/miniconda3/bin/python3 -c "import pandas; import prophet; print('✓ 依赖已安装')"
```

## 当前配置

- **正确的 Python 解释器**: `/Users/sunny/miniconda3/bin/python3`
- **VSCode/Cursor 配置**: `.vscode/settings.json` 已设置为使用 miniconda Python
- **运行脚本**: `run_v8.sh` 已创建并设置了执行权限

