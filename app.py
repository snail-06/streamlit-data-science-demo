# -*- coding: utf-8 -*-
"""
Python Data Science Demo built with Streamlit.
Sections: Home, NumPy performance, Pandas weather analysis,
Linear Regression (housing), Logistic Regression (insurance).
Run:  py -m streamlit run app.py
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

st.set_page_config(
    page_title="Python Data Science Demo",
    page_icon="🐍",
    layout="wide",
)


# ---------- cached data loading ----------
@st.cache_data
def load_weather() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, "nyc_weather.csv"))
    df["WindSpeedMPH"] = pd.to_numeric(df["WindSpeedMPH"], errors="coerce").fillna(0)
    df["Events"] = df["Events"].fillna("None")
    return df


@st.cache_data
def load_housing() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "homeprices.csv"))


@st.cache_data
def load_areas() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "areas.csv"))


@st.cache_data
def load_insurance() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "insurance_data.csv"))


# ---------- navigation ----------
PAGES = {
    "home": "🏠 首页",
    "numpy": "⚡ NumPy 性能对比",
    "pandas": "🐼 Pandas 天气分析",
    "linear": "📈 ML 线性回归",
    "logistic": "🤖 ML 逻辑回归",
}

_qp = dict(st.query_params)
_raw = _qp.get("page", "home")
page = _raw[0] if isinstance(_raw, list) else _raw
if page not in PAGES:
    page = "home"

choice = st.sidebar.radio(
    "功能导航",
    list(PAGES.values()),
    index=list(PAGES.keys()).index(page),
)
page = list(PAGES.keys())[list(PAGES.values()).index(choice)]
st.query_params["page"] = page


# ---------- page views ----------
def show_home() -> None:
    st.title("🐍 Python 数据科学小项目展示")
    st.write(
        "本项目使用 **Streamlit** 搭建网页界面，结合 NumPy、Pandas 和 "
        "scikit-learn，演示数据科学与机器学习中的几个经典练习："
        "NumPy 向量化性能对比、Pandas 天气数据统计分析、房屋价格线性回归、"
        "保险购买意愿逻辑回归。"
    )

    cols = st.columns(4)
    cards = [
        ("⚡ NumPy", "Python 列表与 NumPy 数组百万级加法耗时对比"),
        ("🐼 Pandas", "纽约一月天气数据：最高温、下雨日期、平均风速"),
        ("📈 线性回归", "根据房屋面积预测价格（sklearn LinearRegression）"),
        ("🤖 逻辑回归", "根据年龄预测保险购买概率（sklearn LogisticRegression）"),
    ]
    for col, (title, desc) in zip(cols, cards):
        col.markdown(f"**{title}**\n\n{desc}")

    st.subheader("技术栈")
    st.write("Python 3 · Streamlit · NumPy · Pandas · scikit-learn · Matplotlib")

    st.subheader("目录结构")
    st.code(
        """streamlit-demo/
├── app.py                  # Streamlit 主程序
├── data/                   # 示例数据（csv）
├── screenshots/            # 运行截图
├── requirements.txt
└── README.md""",
        language="text",
    )

    st.info("左侧侧边栏切换功能模块；本地运行：py -m streamlit run app.py")


def show_numpy() -> None:
    st.header("⚡ NumPy 向量化性能对比")
    st.write("对比 Python 原生列表推导与 NumPy 数组执行百万级元素加法的耗时。")

    size = st.selectbox("数组长度", [100_000, 1_000_000, 10_000_000], index=1)

    l1, l2 = range(size), range(size)
    a1, a2 = np.arange(size), np.arange(size)

    t0 = time.time()
    _ = [x + y for x, y in zip(l1, l2)]
    t_list = (time.time() - t0) * 1000

    t0 = time.time()
    _ = a1 + a2
    t_np = (time.time() - t0) * 1000

    m1, m2 = st.columns(2)
    m1.metric("Python 列表耗时 (ms)", f"{t_list:.2f}")
    m2.metric("NumPy 数组耗时 (ms)", f"{t_np:.2f}")
    if t_list > 0:
        st.write(f"NumPy 约快 **{t_list / max(t_np, 1e-9):.1f}** 倍。")

    chart_df = pd.DataFrame(
        {"method": ["Python list", "NumPy array"], "time_ms": [t_list, t_np]}
    ).set_index("method")
    st.bar_chart(chart_df)

    st.write("NumPy 底层使用向量化运算和连续内存，避免了 Python 层逐元素循环，"
             "因此在大规模数值计算上明显更快。")


def show_pandas() -> None:
    st.header("🐼 Pandas 天气数据分析")
    df = load_weather()

    st.subheader("原始数据（纽约 2016 年 1 月）")
    st.dataframe(df, use_container_width=True)

    max_temp = int(df["Temperature"].max())
    rain_days = df.loc[df["Events"] == "Rain", "EST"].tolist()
    avg_wind = float(df["WindSpeedMPH"].mean())

    c1, c2, c3 = st.columns(3)
    c1.metric("最高气温 (°F)", max_temp)
    c2.metric("下雨天数", len(rain_days))
    c3.metric("平均风速 (MPH)", f"{avg_wind:.2f}")

    st.write("下雨日期：", "、".join(rain_days))

    st.subheader("天气事件分布")
    event_counts = df["Events"].value_counts()
    st.bar_chart(event_counts)

    st.subheader("每日气温变化")
    temp_df = df[["EST", "Temperature"]].set_index("EST")
    st.line_chart(temp_df)


def show_linear() -> None:
    st.header("📈 房屋价格线性回归")
    df = load_housing()

    X = df[["area"]].values
    y = df["price"].values
    model = LinearRegression().fit(X, y)

    st.subheader("训练数据")
    st.dataframe(df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(df["area"], df["price"], color="blue", label="Actual data")
    x_line = np.linspace(df["area"].min(), df["area"].max(), 100).reshape(-1, 1)
    ax.plot(x_line, model.predict(x_line), color="red", label="Regression line")
    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("Price")
    ax.legend()
    st.pyplot(fig)

    st.write(f"回归方程：Price = {model.coef_[0]:.2f} × Area + {model.intercept_:.2f}")

    area = st.slider("选择房屋面积 (平方英尺)", 1000, 9000, 3000, step=100)
    pred = model.predict([[area]])[0]
    st.metric("预测房价", f"¥ {pred:,.0f}")

    st.subheader("对 areas.csv 中面积的预测")
    areas = load_areas()
    areas["predicted_price"] = model.predict(areas[["area"]].values).round(0)
    st.dataframe(areas, use_container_width=True)


def show_logistic() -> None:
    st.header("🤖 保险购买意愿逻辑回归")
    df = load_insurance()

    X = df[["age"]].values
    y = df["bought_insurance"].values
    clf = LogisticRegression().fit(X, y)
    acc = accuracy_score(y, clf.predict(X))

    st.subheader("训练数据")
    st.dataframe(df, use_container_width=True)
    st.metric("训练集准确率", f"{acc * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(df.loc[y == 0, "age"], df.loc[y == 0, "bought_insurance"],
               color="gray", label="Did not buy")
    ax.scatter(df.loc[y == 1, "age"], df.loc[y == 1, "bought_insurance"],
               color="green", label="Bought insurance")
    age_grid = np.linspace(df["age"].min(), df["age"].max(), 100).reshape(-1, 1)
    prob = clf.predict_proba(age_grid)[:, 1]
    ax.plot(age_grid, prob, color="red", label="Probability (sigmoid)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Probability / Label")
    ax.legend()
    st.pyplot(fig)

    age = st.slider("选择年龄", 18, 65, 35)
    p = clf.predict_proba([[age]])[0, 1]
    st.metric(f"{age} 岁购买保险的概率", f"{p * 100:.1f}%")
    st.write("预测结果：", "会购买" if p >= 0.5 else "不会购买")


if page == "home":
    show_home()
elif page == "numpy":
    show_numpy()
elif page == "pandas":
    show_pandas()
elif page == "linear":
    show_linear()
else:
    show_logistic()
