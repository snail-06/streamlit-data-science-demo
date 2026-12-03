# Python Data Science Demo（Streamlit 小项目）

一个基于 **Streamlit** 的数据科学与机器学习演示网页，整合 NumPy 性能对比、Pandas 天气数据分析、线性回归房价预测、逻辑回归保险购买预测四个练习模块。

## 功能模块

| 模块 | 说明 | 用到的库 |
| --- | --- | --- |
| ⚡ NumPy 性能对比 | Python 列表与 NumPy 数组百万级加法耗时对比 | NumPy |
| 🐼 Pandas 天气分析 | 纽约 2016 年 1 月天气：最高温、下雨日期、平均风速、事件分布、气温折线 | Pandas |
| 📈 线性回归 | 根据房屋面积预测房价，输出回归方程、预测值与预测表 | scikit-learn, Matplotlib |
| 🤖 逻辑回归 | 根据年龄预测保险购买概率，展示 Sigmoid 概率曲线与训练准确率 | scikit-learn, Matplotlib |

## 运行截图

![首页](screenshots/01_home.png)

![NumPy 性能对比](screenshots/02_numpy.png)

![Pandas 天气分析](screenshots/03_pandas.png)

![线性回归](screenshots/04_linear_regression.png)

![逻辑回归](screenshots/05_logistic_regression.png)

## 技术栈

- Python 3
- Streamlit（网页界面）
- NumPy（数值计算）
- Pandas（数据处理）
- scikit-learn（线性回归、逻辑回归）
- Matplotlib（绘图）

## 目录结构

```
streamlit-demo/
├── app.py                  # Streamlit 主程序
├── data/                   # 示例数据（CSV）
│   ├── nyc_weather.csv
│   ├── homeprices.csv
│   ├── areas.csv
│   └── insurance_data.csv
├── screenshots/             # 运行截图
├── requirements.txt        # Python 依赖清单
├── .gitignore
└── README.md
```

## 本地运行

```powershell
# 1. 安装依赖（全局 Python 环境）
py -m pip install -r requirements.txt

# 2. 启动项目
py -m streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`，左侧侧边栏切换功能模块。

## 发布到 GitHub

1. 在 GitHub 官网新建一个空仓库（不要勾选 README、.gitignore、license）。
2. 在项目目录执行：

```powershell
git init
git add .
git commit -m "Streamlit data science demo"
git branch -M main
git remote add origin https://github.com/<你的GitHub用户名>/streamlit-demo.git
git push -u origin main
```

3. 首次推送按提示登录并授权 GitHub，推送完成后复制仓库链接即可。

## 作者

宗科（计科 242 班，学号 241404060226）
