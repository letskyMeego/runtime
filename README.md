# Установка зависимостей Python
- python -m pip install -U pip
- python -m pip install torch onnx numpy
# Экспорт и упаковка модели
- python export_mlp_onnx.py
- python pack_onnx_to_mpk.py
# Компиляция Runtime
gcc -std=c89 -O2 mini_rt.c -lm -o mini_rt
# Запуск инференса
./mini_rt model.mpk 8
# Работа с памятью (Arena)
Функция `model_load_mpk` читает размерности из файла и выделяет рабочую область (Arena) ровно под 8 входных примеров, если запустить программу с числом меньше 8 (например, `./mini_rt model.mpk 1`), она будет работать корректно, просто используя часть выделенной памяти
