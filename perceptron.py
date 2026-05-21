import numpy as np # A numpy será usada para a criação dos pesos aleatórios iniciais.

class Perceptron:

  def __init__(self):
    pass

  def train(self, inputs, outputs, learning_rate, epochs):
    self.inputs = inputs
    self.outputs = outputs
    self.learning_rate = learning_rate
    self.epochs = epochs
    
    # Os pesos iniciais serão aleatórios na primeira rodada de treino
    # w1, w2, bias são os pesos, ou seja, teta 1, teta 2 e teta 0 respectivamente com relação ao exemplo
    # mostrado em sala de aula.
    w1, w2, bias = np.random.uniform(-1,1), np.random.uniform(-1,1), np.random.uniform(-1,1)

    for i in range(epochs):
      for j in range(len(inputs)):
        # A função de ativação usada é a função sigmoid.
        sigmoid = 1 / (1 + np.exp(- ((inputs[j][0] * w1) + (inputs[j][1] * w2) + bias)))

        # Atualização dos pesos após cada iteração
        w1 = w1 + (learning_rate * (outputs[j][0] - sigmoid) * inputs[j][0])
        w2 = w2 + (learning_rate * (outputs[j][0] - sigmoid) * inputs[j][1])
        bias = bias + (learning_rate * (outputs[j][0] - sigmoid))

    return w1, w2, bias
  
  def predict(self, weights, x1, x2):
    # Na função sigmoid será retornado 1 se o resultado for maior que 0.5 
    # e 0 se o resultado for menor ou igual a 0.
    return 1 if 1 / (1 + np.exp(- ((x1 * weights[0]) + (x2 * weights[1]) + weights[2]))) > 0.5 else 0
  
# Cada item da lista dos dados representa as entradas x1 e x2 do exercicio pratico mostrado em aula.

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]

# A variável outputs representa a saída esperada para o exercicio pratico.
outputs = [[0], [0], [1], [1]]

# Iniciando a classe Perceptron
percp = Perceptron()

# Passamos os dados de entrada e de saída, 
# junto com a taxa de aprendizagem 
# e a quantidade de épocas de treinamento
train = percp.train(inputs, outputs, 0.01, 10000)

# Testando o exercicio pratico

print("Testando o exercicio pratico:")
print("Não = 0")
print("Sim = 1")


# Como a função train retorna os 3 pesos, 
# passamos a variável train no método predict 
# juntamente com as duas entradas que queremos testar
predc = percp.predict(train, 0, 0)
print("Testando com 0 e 0 (Não Estudou e Não Fez o trabalho):")
print("Passou?")
print(predc) 

predc = percp.predict(train, 0, 1)
print("Testando com 0 e 1 (Não Estudou e Fez o trabalho):")
print("Passou?")
print(predc) 

predc = percp.predict(train, 1, 0)
print("Testando com 1 e 0 (Estudou e Não Fez o trabalho):")
print("Passou?")
print(predc) 

predc = percp.predict(train, 1, 1)
print("Testando com 1 e 1 (Estudou e Fez o trabalho):")
print("Passou?")
print(predc) 

# Observação: Não consegui mostrar a atualização de cada peso.
# Fonte: O código foi baseado no artigo "Criando um Perceptron do zero com Python".
# O artigo pode ser encontrado no link: https://medium.com/@alef.mattias/criando-um-perceptron-do-zero-com-python-f23bba2375bf

  



