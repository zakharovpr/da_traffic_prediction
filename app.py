import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from datetime import datetime

# Настройка страницы
st.set_page_config(page_title="Прогнозатор показов", layout="wide")
st.title("📊 Прогнозатор трафика для отдела продаж")
st.markdown("Выберите параметры кампании и получите прогноз показов на 2026 год")

# Загрузка модели и данных
@st.cache_resource
def load_models():
    model = joblib.load('model_lgb_fixed.pkl')
    encoders = joblib.load('encoders_fixed.pkl')
    cat_cols = joblib.load('cat_cols_fixed.pkl')
    df_hist = joblib.load('df_hist_fixed.pkl')
    feature_cols = joblib.load('feature_cols_fixed.pkl')
    name_mapping = joblib.load('name_mapping_fixed.pkl')
    return model, encoders, cat_cols, df_hist, feature_cols, name_mapping

model, encoders, cat_cols, df_hist, feature_cols, name_mapping = load_models()

# Функция очистки имён признаков (для совместимости)
def clean_feature_name(name):
    return re.sub(r'[^a-zA-Z0-9_]', '_', name)

# Функция получения средних лагов
def get_avg_lags(combo_dict):
    mask = pd.Series(True, index=df_hist.index)
    for col in cat_cols:
        if col in combo_dict:
            mask &= (df_hist[col] == combo_dict[col])
    subset = df_hist[mask]
    if len(subset) == 0:
        return {key: df_hist[key].mean() for key in ['lag_1_imp', 'lag_12_imp', 'mean_3_imp', 'mean_6_imp', 'diff_1_imp', 'diff_12_imp']}
    else:
        return {
            'lag_1_imp': subset['lag_1_imp'].mean(),
            'lag_12_imp': subset['lag_12_imp'].mean(),
            'mean_3_imp': subset['mean_3_imp'].mean(),
            'mean_6_imp': subset['mean_6_imp'].mean(),
            'diff_1_imp': subset['diff_1_imp'].mean(),
            'diff_12_imp': subset['diff_12_imp'].mean()
        }

# Функция прогноза для одной комбинации
def predict_single(product, channel, platform, freq_dur, freq_cap, year, month):
    # Формируем полный набор категорий (модальные для отсутствующих)
    default_values = {}
    for col in cat_cols:
        if col == 'Название продукта':
            default_values[col] = product
        elif col == 'Channel':
            default_values[col] = channel
        elif col == 'Platform':
            default_values[col] = platform
        elif col == 'Frequency duration':
            default_values[col] = freq_dur
        elif col == 'Frequency cap':
            default_values[col] = freq_cap
        else:
            default_values[col] = df_hist[col].mode()[0]
    
    lags = get_avg_lags(default_values)
    encoded = [encoders[col].transform([default_values[col]])[0] for col in cat_cols]
    X_raw = encoded + [year, month, 
                       lags['lag_1_imp'], lags['lag_12_imp'],
                       lags['mean_3_imp'], lags['mean_6_imp'],
                       lags['diff_1_imp'], lags['diff_12_imp']]
    X_pred_df = pd.DataFrame([X_raw], columns=feature_cols)
    X_pred_clean = X_pred_df.rename(columns=name_mapping)
    pred_log = model.predict(X_pred_clean)[0]
    return max(0, int(round(np.expm1(pred_log))))

# Функция прогноза с учётом "[Все]"
def predict_summary(product, channel, platform, freq_dur, freq_cap, year, month):
    channels = df_hist['Channel'].unique() if channel == 'Все' else [channel]
    platforms = df_hist['Platform'].unique() if platform == 'Все' else [platform]
    total = 0
    for ch in channels:
        for pl in platforms:
            total += predict_single(product, ch, pl, freq_dur, freq_cap, year, month)
    return total

# -------------------- Боковая панель с фильтрами --------------------
with st.sidebar:
    st.header("⚙️ Параметры прогноза")
    
    # Селекторы
    product = st.selectbox(
        "Продукт",
        options=['Video Network Flex', 'Video Network Online TV', 'Video Network Online Cinema']
    )
    
    channels = sorted(df_hist['Channel'].unique())
    channel = st.selectbox("Канал", options=['Все'] + channels)
    
    platforms = sorted(df_hist['Platform'].unique())
    platform = st.selectbox("Платформа", options=['Все'] + platforms)
    
    freq_durations = sorted(df_hist['Frequency duration'].unique())
    freq_dur = st.selectbox("Период частоты", options=freq_durations)
    
    freq_caps = sorted(df_hist['Frequency cap'].unique())
    freq_cap = st.selectbox("Частота", options=freq_caps)
    
    # Год и месяц
    year = 2026
    month = st.slider("Месяц", min_value=7, max_value=12, value=7, step=1)
    
    st.markdown("---")
    st.caption("Данные обучены на истории до июня 2026. Прогноз использует средние лаги для выбранной комбинации.")

# -------------------- Основная область --------------------
col1, col2 = st.columns([2, 1])

with col1:
    if st.button("📈 Рассчитать прогноз", type="primary"):
        with st.spinner("Идёт расчёт..."):
            pred = predict_summary(product, channel, platform, freq_dur, freq_cap, year, month)
            
            # Отображение результата
            st.success(f"**Прогноз показов на {month}.{year}**")
            st.metric("Показы", f"{pred:,}")
            
            # Дополнительная информация о параметрах
            st.markdown("**Выбранные параметры:**")
            st.write(f"• Продукт: {product}")
            st.write(f"• Канал: {channel}")
            st.write(f"• Платформа: {platform}")
            st.write(f"• Период частоты: {freq_dur}")
            st.write(f"• Частота: {freq_cap}")
            
            # Сравнение с июнем 2026
            st.markdown("---")
            st.subheader("📈 Сравнение с июнем 2026")
            
            # Вычисляем фактические показы за июнь для этой же комбинации (с учётом "Все")
            if channel == 'Все' or platform == 'Все':
                # Для "Все" считаем сумму по всем каналам/платформам
                chs = df_hist['Channel'].unique() if channel == 'Все' else [channel]
                pls = df_hist['Platform'].unique() if platform == 'Все' else [platform]
                fact_june = 0
                for ch in chs:
                    for pl in pls:
                        # Находим средний факт за июнь для этой комбинации
                        mask = (df_hist['Название продукта'] == product) & (df_hist['Channel'] == ch) & (df_hist['Platform'] == pl)
                        june_data = df_hist[mask & (df_hist['Год'] == 2026) & (df_hist['Месяц'] == 6)]
                        if len(june_data) > 0:
                            fact_june += june_data['Показы'].mean()
                if fact_june > 0:
                    st.metric("Фактические показы (июнь 2026)", f"{fact_june:,.0f}")
                    st.metric("Прогноз (июль 2026)", f"{pred:,}")
                    diff = pred - fact_june
                    pct = (diff / fact_june) * 100
                    st.metric("Изменение", f"{diff:+,.0f}", delta=f"{pct:+.1f}%")
                else:
                    st.warning("Нет данных за июнь 2026 для выбранной комбинации.")
            else:
                # Для конкретных канала и платформы
                mask = (df_hist['Название продукта'] == product) & (df_hist['Channel'] == channel) & (df_hist['Platform'] == platform)
                june_data = df_hist[mask & (df_hist['Год'] == 2026) & (df_hist['Месяц'] == 6)]
                if len(june_data) > 0:
                    fact_june = june_data['Показы'].mean()
                    st.metric("Фактические показы (июнь 2026)", f"{fact_june:,.0f}")
                    st.metric("Прогноз (июль 2026)", f"{pred:,}")
                    diff = pred - fact_june
                    pct = (diff / fact_june) * 100
                    st.metric("Изменение", f"{diff:+,.0f}", delta=f"{pct:+.1f}%")
                else:
                    st.warning("Нет данных за июнь 2026 для выбранной комбинации.")

with col2:
    st.info("**Метрики качества модели (тест на апрель–июнь 2026):**")
    st.metric("R²", "0.82")
    st.metric("WAPE", "19.5%")
    st.metric("MAE", "~85 500 показов")
    st.caption("Модель обучена на данных 2025 и январь–март 2026. Тест – апрель–июнь 2026.")

# -------------------- Информация о лагах --------------------
st.markdown("---")
with st.expander("ℹ️ Что такое лаги и как они влияют на прогноз?"):
    st.markdown("""
    **Лаги** — это исторические показатели для той же комбинации параметров, которые модель использует для прогноза:
    
    - **lag_1** – показы в предыдущем месяце (инерция)
    - **lag_12** – показы за тот же месяц год назад (сезонность)
    - **mean_3** – средние показы за последние 3 месяца (устойчивый уровень)
    - **mean_6** – средние показы за последние 6 месяцев (долгосрочный тренд)
    - **diff_1** – изменение по сравнению с прошлым месяцем (тренд)
    - **diff_12** – изменение по сравнению с прошлым годом (годовой рост)
    
    Модель автоматически подставляет **средние значения** этих лагов для выбранной комбинации на основе исторических данных.
    """)