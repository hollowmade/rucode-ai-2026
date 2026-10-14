"""
Задача A: после доучивания на закрытом тесте добавить в архив для жюри новые веса и ответ.

Финальный ответ A считается по весам из A2/weights_private (они появляются после
train.py --pseudo-tests ... --weights-dir weights_private). Без них в архиве жюри не сможет
воспроизвести посылку, поэтому собираем новую версию архива:
    submit/A_MTS_rucode2026-ai-champ-0231_private.zip
= старый архив + weights_private/ + private/submission_seed_42.npz (файл, отправленный в Контест).

Запуск из корня проекта, после шага predict.py private_test.npz --weights-dir weights_private:
    python submit/add_private_A.py
"""
import glob
import os
import zipfile

SRC = 'submit/A_MTS_rucode2026-ai-champ-0231.zip'
DST = 'submit/A_MTS_rucode2026-ai-champ-0231_private.zip'
TOP = 'A_MTS_rucode2026-ai-champ-0231'

weights = sorted(glob.glob('A2/weights_private/*'))
assert len(weights) >= 9, f'в A2/weights_private только {len(weights)} файлов — доучивание не закончено?'
assert os.path.exists('A2/submission_seed_42.npz'), 'нет A2/submission_seed_42.npz — сначала predict.py'

with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(DST, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as dst:
    for item in src.infolist():
        data = src.read(item.filename)
        if item.filename == f'{TOP}/README.md':
            data += ('\n## Закрытый тест\n\n'
                     'Посылка на закрытом тесте — `private/submission_seed_42.npz`. Она сделана по весам из\n'
                     '`weights_private/` (самообучение на открытом и закрытом тестах, см. команду выше):\n'
                     '```\npython predict.py private_test.npz --weights-dir weights_private\n```\n'
                     '`predict.py` воспроизводит этот файл байт-в-байт.\n').encode('utf-8')
        dst.writestr(item, data)
    for w in weights:
        dst.write(w, f'{TOP}/weights_private/{os.path.basename(w)}')
    dst.write('A2/submission_seed_42.npz', f'{TOP}/private/submission_seed_42.npz')
print(f'Готово: {DST} (+{len(weights)} весов weights_private и ответ на закрытом тесте). '
      f'Загрузите его новой версией архива A на диск.')
