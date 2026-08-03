# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 18:27:54 2026

@author: fatih
"""
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, classification_report
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
import pandas as pd

np.random.seed(42)
veriler = pd.read_csv("data-selected-columns.csv")

X = veriler.iloc[:,2:].values
y = veriler.iloc[:,1]
 
le = LabelEncoder()
y = le.fit_transform(y)

X_train, x_test, Y_train, y_test = train_test_split(
    X,y, test_size=0.2, random_state=42, stratify=y )

for i, ornek in enumerate((x_test)):
    print(f"ornek {i+1}: {ornek}")

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train = poly.fit_transform(X_train)
x_test = poly.transform(x_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
x_test = scaler.transform(x_test)

class Layer_Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights = 0.10 * np.random.randn(n_inputs,n_neurons)
        self.biases = np.zeros((1,n_neurons))
    
    def forward(self, inputs):
        self.inputs = inputs
        self.outputs = np.dot(inputs, self.weights) + self.biases
    
    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)
        
class Activation_LeakyReLU:
    def forward(self,inputs):
        self.inputs = inputs
        self.outputs = np.where(inputs>0, inputs, 0.001*self.inputs)
    
    def backward(self, dvalues):
        self.dinputs = dvalues * np.where(self.inputs>0, 1, 0.001)

class Activation_SoftMax:
    def forward(self,inputs):    
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.outputs = exp_values / np.sum(exp_values, axis=1, keepdims=True)

class SoftMax_Loss_Cross_Entropy:
    def backward(self,softmax_outputs, Y_train):
        self.dinputs = softmax_outputs.copy()
        self.dinputs[np.arange(len(Y_train)),Y_train] -= 1
        kanser_agirligi = 3.0
        kanser_indexleri = (Y_train == 1)
        self.dinputs[kanser_indexleri] *= kanser_agirligi
        self.dinputs /= len(Y_train)
        
layer1 = Layer_Dense(44,32)
layer2 = Layer_Dense(32,32)
layer3 = Layer_Dense(32,2)
A_ReLu1 = Activation_LeakyReLU()
A_ReLu2 = Activation_LeakyReLU()
A_SoftMax = Activation_SoftMax()
loss_grad = SoftMax_Loss_Cross_Entropy()

learning_rate = 0.02
Epochs = 10000

for epoch in range(Epochs):

    layer1.forward(X_train)
    A_ReLu1.forward(layer1.outputs)
    layer2.forward(A_ReLu1.outputs)
    A_ReLu2.forward(layer2.outputs)
    layer3.forward(A_ReLu2.outputs)
    A_SoftMax.forward(layer3.outputs)
    
    probs = np.clip(A_SoftMax.outputs, 1e-7, 1-1e-7)
    correct_probs = probs[np.arange(len(Y_train)),Y_train]
    loss = np.mean(-np.log(correct_probs))
    
    predictions = np.argmax(probs, axis=1)
    accuracy = np.mean(predictions == Y_train) * 100

    loss_grad.backward(A_SoftMax.outputs, Y_train)
    layer3.backward(loss_grad.dinputs)
    A_ReLu2.backward(layer3.dinputs)
    layer2.backward(A_ReLu2.dinputs)
    A_ReLu1.backward(layer2.dinputs)
    layer1.backward(A_ReLu1.dinputs)    

    layer1.weights -= learning_rate * layer1.dweights
    layer1.biases -= learning_rate * layer1.dbiases
    layer2.weights -= learning_rate * layer2.dweights
    layer2.biases -= learning_rate * layer2.dbiases
    layer3.weights -= learning_rate * layer3.dweights
    layer3.biases -= learning_rate * layer3.dbiases

    
    if epoch % 1000 == 0:
        print(f"epoch: {epoch}, loss: {loss:.4f}, accuracy: {accuracy:.4f}")

layer1.forward(x_test)
A_ReLu1.forward(layer1.outputs)
layer2.forward(A_ReLu1.outputs)
A_ReLu2.forward(layer2.outputs)
layer3.forward(A_ReLu2.outputs)
A_SoftMax.forward(layer3.outputs)

kanser_olasiliklari = A_SoftMax.outputs[:,1]
test_predictions = (kanser_olasiliklari >0.30 ).astype(int)
test_accuracy = np.mean(test_predictions == y_test) * 100
print(f"accuracy: {test_accuracy:.4f}")

kanser_cesitleri = ["Benign","Malignant"]


for i, (tahmin, gercek) in enumerate(zip(test_predictions, y_test)):
    durum = " Doğru" if tahmin == gercek else " Yanlış"
    print(f"Örnek {i+1:<3}: Tahmin: {kanser_cesitleri[tahmin]:<10} | Gerçek: {kanser_cesitleri[gercek]:<10} | {durum}")

for i, ornek in enumerate(A_SoftMax.outputs):
    print(f"Örnek: {i+1}: {ornek}")
    
    
print("\n")
tn,fp,fn,tp = confusion_matrix(y_test, test_predictions).ravel()
print(f"toplam teste girenleri sayısı: {len(y_test)}")
print(f"gerçekten kanserli olanları tespit edilen(TP):{tp}")
print(f"kanserli olmayıp kanserli tespit edilen(FP):{fp}")
print(f"kanseli olup kanserli olayanları tespit edilen(FN):{fn}")
print(f"sağlıklı olup sağlıklı olanları tespit edilen(TN):{tn}")
print("\n")
analysis = classification_report(y_test, test_predictions, target_names=["Benign (0)", "Malignant (1)"])
print(analysis)
print(f"%{f1_score(y_test, test_predictions )*100:.2f}") 







































    