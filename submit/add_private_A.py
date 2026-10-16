"""
Задача A: собрать архив для жюри с весами, доученными на закрытом тесте, и ответом на нём.

Финальный ответ A считается по весам из A3/weights_private (появляются после
    python train.py --pseudo-tests public_test.npz private_test.npz --weights-dir weights_private
в папке A3). Без них жюри не сможет воспроизвести посылку, поэтому архив собирается заново:
    submit/A_MTS_rucode2026-ai-champ-0231_private.zip
= код A3 + weights/ (публичный тест) + weights_private/ (закрытый тест)
  + submission_seed_42.npz (ответ на закрытом тесте, отправленный в Контест)
  + public/submission_seed_42.npz (ответ на публичном тесте).

Запуск из корня проекта, после predict.py private_test.npz --weights-dir weights_private:
    python submit/add_private_A.py
"""
import os
import zipfile

SRC = 'A3'
DST = 'submit/A_MTS_rucode2026-ai-champ-0231_private.zip'
TOP = 'A_MTS_rucode2026-ai-champ-0231'
CODE = ['README.md', 'requirements.txt', 'train.py', 'predict.py', 'base_train.py', 'model_utils.py']


def walk(folder):
    for root, _, files in os.walk(os.path.join(SRC, folder)):
        for f in sorted(files):
            yield os.path.join(root, f)


private = list(walk('weights_private'))
assert len([p for p in private if p.endswith('.pt')]) >= 15, \
    f'в {SRC}/weights_private мало весов ({len(private)}) — доучивание не закончено?'
assert os.path.exists(os.path.join(SRC, 'weights_private', 'metadata.json')), 'нет weights_private/metadata.json'
assert os.path.exists(os.path.join(SRC, 'submission_seed_42.npz')), 'нет A3/submission_seed_42.npz — сначала predict.py'
assert os.path.exists(os.path.join(SRC, 'public_submission_seed_42.npz')), 'нет A3/public_submission_seed_42.npz'

note = ('\n## Закрытый тест\n\n'
        'Посылка на закрытом тесте — `submission_seed_42.npz` в корне архива. Она сделана по весам из\n'
        '`weights_private/` (самообучение на открытом и закрытом тестах без их разметки):\n'
        '```\npython predict.py private_test.npz --weights-dir weights_private\n```\n'
        'Ответ на публичном тесте (по весам `weights/`) — `public/submission_seed_42.npz`.\n').encode('utf-8')

with zipfile.ZipFile(DST, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in CODE:
        data = open(os.path.join(SRC, f), 'rb').read()
        z.writestr(f'{TOP}/{f}', data + note if f == 'README.md' else data)
    for p in list(walk('weights')) + private:
        z.write(p, f'{TOP}/' + os.path.relpath(p, SRC).replace(os.sep, '/'))
    z.write(os.path.join(SRC, 'submission_seed_42.npz'), f'{TOP}/submission_seed_42.npz')
    z.write(os.path.join(SRC, 'public_submission_seed_42.npz'), f'{TOP}/public/submission_seed_42.npz')
print(f'Готово: {DST} ({len(private)} файлов weights_private). Загрузите его новой версией архива A на диск.')
