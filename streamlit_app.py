import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогнозы цен на недвижимость", layout="wide")
st.title("Сравнение прогнозов цен на недвижимость")

left, right = st.columns(2)
base = left.file_uploader("Базовая выборка", type="csv")
new = right.file_uploader("Новая выборка", type="csv")

samples = {}
if base is not None:
    samples["Базовая"] = pd.read_csv(base)["prediction"]
    
if new is not None:
    samples["Новая"] = pd.read_csv(new)["prediction"]

if not samples:
    st.stop()

stats = pd.DataFrame({name: values.describe() for name, values in samples.items()}).T
stats = stats[["count", "mean", "25%", "50%", "75%", "min", "max"]]
stats.columns = ["Объявления", "Среднее", "25%", "Медиана", "75%", "Минимум", "Максимум"]
stats["Объявления"] = stats["Объявления"].astype(int)
st.dataframe(stats.round(2), width="stretch")


data = pd.concat(samples, names=["Выборка", "Строка"]).rename("Цена").reset_index()
data["Доля"] = 1 / data.groupby("Выборка")["Цена"].transform("size")
colors = alt.Scale(domain=["Базовая", "Новая"], range=["#2474CC", "#A0440E"])

left, right = st.columns(2)
left.subheader("Распределение цен")

histogram = alt.Chart(data).mark_bar(opacity=0.65).encode(
    x=alt.X("Цена:Q", bin=alt.Bin(maxbins=25), title="Прогноз цены"),
    y=alt.Y("sum(Доля):Q", stack=None, axis=alt.Axis(format=".0%"), title="Доля объявлений"),
    color=alt.Color("Выборка:N", scale=colors, legend=alt.Legend(orient="bottom")),
    tooltip=["Выборка:N", alt.Tooltip("sum(Доля):Q", format=".1%", title="Доля")],
)

left.altair_chart(histogram, width="stretch")

right.subheader("Медиана и разброс")
boxplot = alt.Chart(data).mark_boxplot(size=42).encode(
    x=alt.X("Цена:Q", title="Прогноз цены", scale=alt.Scale(zero=False)),
    y=alt.Y("Выборка:N", title=None),
    color=alt.Color("Выборка:N", scale=colors, legend=None),
)
right.altair_chart(boxplot, width="stretch")
