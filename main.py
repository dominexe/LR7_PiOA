import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import os
warnings.filterwarnings('ignore')

# Настройка стиля
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def preprocess_pokemon_data():
    df = pd.read_csv('PokemonData.csv')
    print(f'Загружено строк: {df.shape[0]}')
    print(f'Колонки: {list(df.columns)}')

    # Удаление полностью пустых строк
    df = df.dropna(how='all')

    # Удаление дубликатов
    df = df.drop_duplicates()

    # Разделение колонок по типам
    numeric_cols = df.select_dtypes(include='number').columns
    categorical_cols = df.select_dtypes(include='object').columns

    # Заполнение пропусков в числовых колонках медианой
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Заполнение пропусков в категориальных колонках модой
    for col in categorical_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # Приведение типов данных
    if 'Num' in df.columns:
        df['Num'] = df['Num'].fillna(0).astype('int64')
    if 'Generation' in df.columns:
        df['Generation'] = df['Generation'].fillna(df['Generation'].median()).astype('int64')
    if 'HP' in df.columns:
        df['HP'] = pd.to_numeric(df['HP'], errors='coerce').fillna(0).astype('int64')
    if 'Attack' in df.columns:
        df['Attack'] = pd.to_numeric(df['Attack'], errors='coerce').fillna(0).astype('int64')
    if 'Defense' in df.columns:
        df['Defense'] = pd.to_numeric(df['Defense'], errors='coerce').fillna(0).astype('int64')
    if 'SpAtk' in df.columns:
        df['SpAtk'] = pd.to_numeric(df['SpAtk'], errors='coerce').fillna(0).astype('int64')
    if 'SpDef' in df.columns:
        df['SpDef'] = pd.to_numeric(df['SpDef'], errors='coerce').fillna(0).astype('int64')
    if 'Speed' in df.columns:
        df['Speed'] = pd.to_numeric(df['Speed'], errors='coerce').fillna(0).astype('int64')
    if 'Type1' in df.columns:
        df['Type1'] = df['Type1'].astype('category')
    if 'Type2' in df.columns:
        df['Type2'] = df['Type2'].astype('category')
    if 'Legendary' in df.columns:
        df['Legendary'] = df['Legendary'].map({'TRUE': True, 'FALSE': False}).astype('bool')

    # ДИАГНОСТИКА - добавим проверку данных
    print(f'\nДиагностика данных:')
    print(f'Attack - тип: {df["Attack"].dtype}, min: {df["Attack"].min()}, max: {df["Attack"].max()}')
    print(f'Defense - тип: {df["Defense"].dtype}, min: {df["Defense"].min()}, max: {df["Defense"].max()}')
    print(f'Legendary - тип: {df["Legendary"].dtype}, уникальные значения: {df["Legendary"].unique()}')
    print(f'Обработано строк: {df.shape[0]}')
    print(f'Пропусков осталось: {df.isnull().sum().sum()}')

    return df

def show_seaborn(df, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)
    numeric_cols = df.select_dtypes(include='number').columns

    # hist/kde
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='HP', kde=True, bins=30, color='skyblue')
    plt.title('Распределение HP покемонов (hist + kde)')
    plt.xlabel('HP (очки здоровья)')
    plt.ylabel('Частота')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'seaborn_hist_kde.png'), dpi=200)
    plt.show()
    plt.close()

    # scatterplot
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df, x='Attack', y='Defense', hue='Type1', alpha=0.7, palette='tab10')
    plt.title('Зависимость защиты от атаки по типу покемона')
    plt.xlabel('Атака')
    plt.ylabel('Защита')
    plt.legend(title='Тип (Type1)', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'seaborn_scatter.png'), dpi=200, bbox_inches='tight')
    plt.show()
    plt.close()

    # boxplot
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Type1', y='Attack', palette='Set2')
    plt.title('Распределение атаки по первому типу (boxplot)')
    plt.xlabel('Первый тип (Type1)')
    plt.ylabel('Атака')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'seaborn_boxplot.png'), dpi=200)
    plt.show()
    plt.close()

    # heatmap
    # Исключаем Num и Generation из корреляции, оставляем только боевые характеристики
    stat_cols = [c for c in numeric_cols if c not in ['Num', 'Generation']]
    corr = df[stat_cols].corr()
    plt.figure(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
    plt.title('Матрица корреляций числовых характеристик')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'seaborn_heatmap.png'), dpi=200)
    plt.show()
    plt.close()


def show_plotly(df, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)

    # scatterplot
    fig_scatter = px.scatter(df, x='Attack', y='Defense', color='Type1',
                             hover_data=['Name', 'HP', 'Legendary'],
                             title='интерактивный scatterplot: атака vs защита по типам')
    fig_scatter.write_html(os.path.join(output_dir, 'plotly_scatter.html'))
    fig_scatter.show()  # показываем в браузере

    # line plot
    gen_avg = df.groupby('Generation')['Attack'].mean().reset_index()
    fig_line = px.line(gen_avg, x='Generation', y='Attack', markers=True,
                       title='средняя атака покемонов по поколениям')
    fig_line.write_html(os.path.join(output_dir, 'plotly_line.html'))
    fig_line.show()  # показываем в браузере

    # bar chart
    type_counts = df['Type1'].value_counts().reset_index(name='count')
    type_counts.columns = ['Type1', 'count']
    fig_bar = px.bar(type_counts, x='Type1', y='count',
                     title='количество покемонов по первому типу')
    fig_bar.write_html(os.path.join(output_dir, 'plotly_bar.html'))
    fig_bar.show()  # показываем в браузере

    # heatmap
    stat_cols = ['HP', 'Attack', 'Defense', 'SpAtk', 'SpDef', 'Speed']
    corr = df[stat_cols].corr()
    fig_heatmap = px.imshow(corr, text_auto='.2f', aspect='auto',
                            color_continuous_scale='RdBu_r',
                            title='интерактивная матрица корреляций характеристик')
    fig_heatmap.update_layout(height=500)
    fig_heatmap.write_html(os.path.join(output_dir, 'plotly_heatmap.html'))
    fig_heatmap.show()  # показываем в браузере

    # dropdown
    features = ['HP', 'Attack', 'Defense', 'Speed']
    buttons = []
    fig_dropdown = make_subplots(rows=1, cols=1)

    for i, feat in enumerate(features):
        fig_dropdown.add_trace(go.Histogram(x=df[feat], name=feat, visible=(i == 0)), row=1, col=1)
        visible = [False] * len(features)
        visible[i] = True
        buttons.append(dict(
            method='update',
            args=[{'visible': visible}, {'title': f'распределение признака: {feat}'}],
            label=feat
        ))

    fig_dropdown.update_layout(
        title='выбор характеристики для отображения распределения',
        xaxis_title='значение', yaxis_title='частота',
        updatemenus=[dict(buttons=buttons, direction='down', showactive=True,
                          x=0.05, y=1.15, xanchor='left', yanchor='top')],
        height=450
    )
    fig_dropdown.write_html(os.path.join(output_dir, 'plotly_dropdown.html'))
    fig_dropdown.show()  # показываем в браузере

if __name__ == '__main__':
    df = preprocess_pokemon_data()
    show_seaborn(df)
    show_plotly(df)