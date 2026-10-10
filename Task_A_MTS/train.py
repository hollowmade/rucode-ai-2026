import numpy as np
from catboost import CatBoostClassifier
import os

# 1. Фиксируем сид
SEED = 42
np.random.seed(SEED)

def main():
    print("Проверяем наличие файлов для Задачи А...")
    if not os.path.exists('train.npz') or not os.path.exists('public_test.npz'):
        print("ОШИБКА: Файлы train.npz и public_test.npz не найдены!")
        print("Скачай их с диска и положи в папку Task_A_MTS.")
        return

    print("Загружаем данные (аудио-векторы)...")
    train_data = np.load('train.npz', allow_pickle=True)
    test_data = np.load('public_test.npz', allow_pickle=True)

    X_train = train_data['embeddings']
    y_train = train_data['targets']
    X_test = test_data['embeddings']

    # 2. Обучаем модель на эмбеддингах
    # Используем CatBoost, так как он у нас уже установлен и отлично находит нелинейности
    print("Обучаем модель (может занять пару минут)...")
    model = CatBoostClassifier(
        iterations=300,        # Для эмбеддингов много деревьев не нужно
        learning_rate=0.1,
        random_seed=SEED,
        eval_metric='TotalF1', # В задаче метрика macro-F1
        verbose=50,
        task_type='CPU'
    )
    
    model.fit(X_train, y_train)

    # 3. Делаем предсказания
    print("Делаем предсказания эмоций...")
    preds = model.predict(X_test)
    
    # CatBoost возвращает двумерный массив [[класс], [класс]], делаем его плоским
    preds = preds.flatten()

    # 4. Сохраняем в требуемом NPZ формате
    filename = f'submission_seed_{SEED}.npz'
    np.savez(filename, embeddings=X_test, targets=preds)
    
    print(f"\n🔥 УСПЕХ! Файл {filename} создан.")
    print("Теперь можешь загрузить его в задачу А в Контесте.")

if __name__ == '__main__':
    main()
