# -*- coding: utf-8 -*-
"""
Created on Thu Jul 23 13:05:24 2026

@author: fatih
"""

from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np
import pandas as pd

np.random.seed(42)
veriler = pd.read_csv("data-selected-columns.csv")

X = veriler.iloc[:,2:]
y = veriler.iloc[:,1]

le = LabelEncoder()
y = le.fit_transform(y)

X_train, x_test, Y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42,stratify=y )

poly = PolynomialFeatures()
X_train = poly.fit_transform(X_train)
x_test = poly.transform(x_test)



class Layer_Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights = 0.10* np.random.randn(n_inputs,n_neurons)
        self.biases = np.zeros((1, n_neurons))
    def forward(self,inputs):
        self.inputs = inputs
        self.outputs = np.dot(inputs, self.weights) + self.biases
    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)
    
class Activation_LeakyReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.outputs = np.where(inputs>0, inputs, 0.001*inputs)
    def backward(self,dvalues):
        self.dinputs = dvalues * np.where(self.inputs>0, 1,0.001)
        
class Activation_Sigmoid:
    def forward(self,inputs):
        self.inputs = inputs
        self.outputs = 1/(1 + np.exp(-inputs))
        
        
class Sigmoıid_Loss_CrossEntropy:
    def backward(self,sigmoid_outputs,Y_train):
        y_true = Y_train.reshape(-1, 1)
        self.dinputs = sigmoid_outputs - y_true
        kanser_agirligi =3.0
        kanser_indexleri = (Y_train == 1)
        self.dinputs[kanser_indexleri] *= kanser_agirligi
        self.dinputs /= len(y_true)


learning_rate = 0.02
Epochs = 10000


kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kf_accuracies = []
all_y_test = []
all_prob_ensemble = []  

for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
    X_train, x_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, y_test = y[train_index], y[test_index] 
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    x_test= scaler.transform(x_test)
    X_train = X_train[:,1:]
    x_test  = x_test[:,1:]
    
    layer1 = Layer_Dense(X_train.shape[1],32)
    layer2 = Layer_Dense(32,32)
    layer3 = Layer_Dense(32,1)
    A_ReLu1 = Activation_LeakyReLU()
    A_ReLu2 = Activation_LeakyReLU()
    A_Sigmoid = Activation_Sigmoid()
    loss_grad = Sigmoıid_Loss_CrossEntropy()
    
    for epoch in range(Epochs):
        
        layer1.forward(X_train)
        A_ReLu1.forward(layer1.outputs)
        layer2.forward(A_ReLu1.outputs)
        A_ReLu2.forward(layer2.outputs)
        layer3.forward(A_ReLu2.outputs)
        A_Sigmoid.forward(layer3.outputs)
        
        y_true = Y_train.reshape(-1, 1)
        
        probs = np.clip(A_Sigmoid.outputs, 1e-7, 1-1e-7)
        kanser_agirligi = 3.0
        sample_losses = -(y_true * np.log(probs) * kanser_agirligi + (1 - y_true) * np.log(1 - probs))
        loss = np.mean(sample_losses)

        predictions = (probs>0.5).astype(int)
        accuracy = np.mean(predictions == y_true) *100    

        loss_grad.backward(A_Sigmoid.outputs, y_true)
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
        
        
        
    layer1.forward(x_test)
    A_ReLu1.forward(layer1.outputs)
    layer2.forward(A_ReLu1.outputs)
    A_ReLu2.forward(layer2.outputs)
    layer3.forward(A_ReLu2.outputs)
    A_Sigmoid.forward(layer3.outputs)
    
    kanser_olasiliklari = A_Sigmoid.outputs.flatten()
    all_y_test.extend(y_test)
    all_prob_ensemble.extend(kanser_olasiliklari)
    
    test_predictions = (kanser_olasiliklari>0.30).astype(int)
    test_accuracy = np.mean(test_predictions == y_test) * 100
    print(f"accuracy : {test_accuracy:.2f}")        
    
    kanser_cesitleri = ["Benign","Malignant"]
            
    """for i, (tahmin, gercek) in enumerate(zip(test_predictions, y_test)):
        durum = " Doğru" if tahmin == gercek else " Yanlış"
        print(f"Örnek {i+1:<3}: Tahmin: {kanser_cesitleri[tahmin]:<10} | Gerçek: {kanser_cesitleri[gercek]:<10} | {durum}")"""
    
    """for i, ornek in enumerate(kanser_olasiliklari):
        print(f"Örnek {i+1}: {ornek:.4f}")"""
        
        
    print("\n")
    tn,fp,fn,tp = confusion_matrix(y_test, test_predictions).ravel()
    print(f"toplam teste girenleri sayısı: {len(y_test)}")
    print(f"gerçekten kanserli olanları tespit edilen(TN):{tn}")
    print(f"kanserli olmayıp kanserli tespit edilen(FP):{fp}")
    print(f"kanseli olup kanserli olayanları tespit edilen(FN):{fn}")
    print(f"sağlıklı olup sağlıklı olanları tespit edilen(TP):{tp}")
    print("\n")
    analysis = classification_report(y_test, test_predictions, target_names=["Benign (0)", "Malignant (1)"])
    print(analysis)
    print(f"%{f1_score(y_test, test_predictions )*100:.2f}") 
    
fpr, tpr, thresholds = roc_curve(all_y_test, all_prob_ensemble)

# AUC değerini hesapla
roc_auc = auc(fpr, tpr)

# Grafiği Çizdir
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ANN (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Şans Çizgisi')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı (False Positive Rate)')
plt.ylabel('Gerçek Pozitif Oranı (True Positive Rate)')
plt.title('ANN Algoritması ROC Eğrisi (5-Fold CV)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()         
        
        
        
        
        
    
        
        
        
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    