# pairwise-exif-orientation

## 领域

应用开发

## 主题

图片方向与 EXIF

## 说明

读取按方向、导出按重写、缓存按方向。

## 目录

- `mobile/__init__.py`
- `mobile/exif.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_exif.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
