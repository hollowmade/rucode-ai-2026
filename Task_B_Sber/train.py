import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
import os

# 1. Фиксируем сид (для защиты)
SEED = 42
np.random.seed(SEED)

def main():
    print("Проверяем наличие файлов...")
    if not os.path.exists('train.csv') or not os.path.exists('public_test.csv'):
        print("ОШИБКА: Файлы train.csv и public_test.csv не найдены!")
        print("Пожалуйста, скачай их с Google Диска и положи в эту же папку.")
        return

    print("Загружаем данные...")
    train = pd.read_csv('train.csv')
    test = pd.read_csv('public_test.csv')

    # 2. Функция умной предобработки
    def preprocess_data(df):
        data = df.copy()
        
        # Логичные замены пропусков на 0
        data.loc[data['has_credit'] == 0, 'loan_amount'] = data.loc[data['has_credit'] == 0, 'loan_amount'].fillna(0)
        data.loc[data['previous_insurance'] == 0, 'insurance_claims'] = data.loc[data['previous_insurance'] == 0, 'insurance_claims'].fillna(0)
        data['mobile_app_usage'] = data['mobile_app_usage'].fillna(0)
        
        # Категориальные признаки
        cat_cols = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']
        data[cat_cols] = data[cat_cols].fillna('Missing')
        
        return data

    print("Обрабатываем данные...")
    X_train = preprocess_data(train.drop(['customer_id', 'accepted'], axis=1))
    y_train = train['accepted']

    X_test = preprocess_data(test.drop(['customer_id'], axis=1))

    # Список текстовых колонок
    cat_features = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']

    # 3. Инициализация и обучение продвинутой модели
    print("Обучаем CatBoost (это займет около минуты)...")
    model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        random_seed=SEED,
        cat_features=cat_features,
        eval_metric='F1',
        verbose=100
    )

    model.fit(X_train, y_train)

    # 4. Предсказания и сохранение
    print("Делаем предсказания...")
    preds = model.predict(X_test)

    sub = pd.DataFrame({
        'customer_id': test['customer_id'],
        'accepted': preds
    })

    filename = f'submission_seed_{SEED}.csv'
    sub.to_csv(filename, index=False)
    print(f"\n🔥 УСПЕХ! Файл {filename} создан.")
    print("Теперь загружай этот файл в Яндекс Контест.")

if __name__ == '__main__':
    main()
