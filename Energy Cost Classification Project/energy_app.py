import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from datetime import datetime

def load_ml_components():
    with open('energy_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    try:
        with open('target_encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
    except:
        encoder = None
    return model, features, label_encoders, encoder

def preprocess_data(data, label_encoders):
    processed_data = data.copy()
    for column, encoder in label_encoders.items():
        if column in processed_data.columns:
            processed_data[column] = encoder.transform(processed_data[column].astype(str))
    return processed_data

st.set_page_config(
    page_title="Анализатор энергозатрат",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    .prediction-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2e86ab;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">⚡ Аналитическая система энергопотребления</div>', unsafe_allow_html=True)

st.write("""
Система искусственного интеллекта для автоматической категоризации затрат на энергоресурсы. 
Загрузите данные или введите параметры для получения прогноза.
""")

model, feature_columns, label_encoders, encoder = load_ml_components()

analysis_mode = st.radio(
    "Выберите режим анализа:",
    ["📁 Анализ файла с данными", "🔍 Индивидуальный расчет"],
    horizontal=True
)

if analysis_mode == "📁 Анализ файла с данными":
    st.markdown('<div class="section-header">Массовый анализ данных</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Перетащите CSV файл для анализа", type="csv")
    
    if uploaded_file:
        try:
            data = pd.read_csv(uploaded_file)
            st.success(f"Файл обработан: {len(data)} записей обнаружено")
            
            if all(col in data.columns for col in feature_columns):
                processed_data = preprocess_data(data[feature_columns], label_encoders)
                predictions = model.predict(processed_data)
                probabilities = model.predict_proba(processed_data)
                
                category_names = {0: 'Экономный', 1: 'Стандартный', 2: 'Высокий'}
                result_categories = [category_names[p] for p in predictions]
                confidence_scores = np.max(probabilities, axis=1)
                
                data['Уровень_затрат'] = result_categories
                data['Достоверность'] = confidence_scores
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Всего записей", len(data))
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_confidence = np.mean(confidence_scores) * 100
                    st.metric("Средняя точность", f"{avg_confidence:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    dominant_category = max(set(result_categories), key=result_categories.count)
                    st.metric("Преобладающий класс", dominant_category)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                category_counts = pd.Series(result_categories).value_counts()
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                
                ax1.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
                ax1.set_title('Распределение категорий затрат')
                
                ax2.hist(confidence_scores, bins=15, alpha=0.7, color='skyblue')
                ax2.set_xlabel('Уровень достоверности')
                ax2.set_ylabel('Количество записей')
                ax2.set_title('Гистограмма достоверности прогнозов')
                
                st.pyplot(fig)
                
                csv_data = data.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 Выгрузить результаты анализа",
                    data=csv_data,
                    file_name=f"анализ_энергозатрат_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
                
            else:
                missing = [col for col in feature_columns if col not in data.columns]
                st.error(f"Отсутствуют необходимые столбцы: {missing}")
                
        except Exception as e:
            st.error(f"Ошибка обработки: {str(e)}")

else:
    st.markdown('<div class="section-header">Индивидуальный расчет затрат</div>', unsafe_allow_html=True)
    
    st.write("Введите параметры энергопотребления для расчета категории затрат:")
    
    input_values = {}
    cols = st.columns(2)
    
    for i, feature in enumerate(feature_columns):
        with cols[i % 2]:
            if feature in label_encoders:
                options = list(label_encoders[feature].classes_)
                selected_option = st.selectbox(f"Параметр: {feature}", options)
                input_values[feature] = label_encoders[feature].transform([selected_option])[0]
            else:
                input_values[feature] = st.number_input(
                    f"Параметр: {feature}",
                    value=0.0,
                    key=feature
                )
    
    if st.button("🔄 Проанализировать затраты", type="primary"):
        input_df = pd.DataFrame([input_values])
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        
        category_map = {0: 'Экономный', 1: 'Стандартный', 2: 'Высокий'}
        predicted_category = category_map[prediction]
        confidence = np.max(probabilities) * 100
        
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.subheader("Результат анализа")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.metric("Категория затрат", predicted_category)
        
        with col_b:
            st.metric("Уровень достоверности", f"{confidence:.1f}%")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        prob_df = pd.DataFrame({
            'Категория': [category_map[i] for i in range(len(probabilities))],
            'Вероятность': probabilities
        })
        
        fig, ax = plt.subplots(figsize=(10, 4))
        bars = ax.barh(prob_df['Категория'], prob_df['Вероятность'], color=['#4CAF50', '#FFC107', '#F44336'])
        ax.set_xlim(0, 1)
        ax.set_xlabel('Вероятность принадлежности')
        ax.set_title('Распределение вероятностей по категориям')
        
        for bar, prob in zip(bars, prob_df['Вероятность']):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{prob:.1%}', ha='left', va='center')
        
        st.pyplot(fig)

st.markdown("---")
st.markdown("""
### 📊 О системе анализа энергозатрат

**Назначение системы:** Автоматическая классификация уровня расходов на энергоресурсы  
**Методология:** Машинное обучение на основе алгоритмов градиентного бустинга  
**Входные данные:** Параметры энергопотребления и характеристики объектов  
**Выходные категории:** Экономный, Стандартный, Высокий уровень затрат  

*Система разработана для оптимизации управления энергетическими ресурсами*
""")

st.caption("© 2025 Система анализа энергопотребления | Все права защищены")