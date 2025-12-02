import random


with open("datos_decision.txt", "r") as file:
    lines = file.readlines()

random.shuffle(lines)
split_point = int(len(lines) * 0.7)

# Dividir los datos en dos conjuntos
entrenamiento_set = lines[:split_point]  # 90% de los datos
prueba_set = lines[split_point:]   # 10% de los datos


with open("train_set70ID3.txt", "w") as train_file:
    train_file.writelines(entrenamiento_set)


with open("test_set30ID3.txt", "w") as test_file:
    test_file.writelines(prueba_set)
