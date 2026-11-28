# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 23:02:20 2026

@author: fatih
"""
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from xgboost import XGBClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

np.random.seed(42)
veriler = pd.read_csv("data-selected-columns.csv")

X = veriler.iloc[:,2:].values
y = veriler.iloc[:,1].values

le = LabelEncoder()
y = le.fit_transform(y)

class Layer_Dense:
    def __init__(self,n_inputs, n_neurons):
        self.weights = 0.10 * np.random.randn(n_inputs,n_neurons)
        self.biases = np.zeros((1, n_neurons))
    def forward(self, inputs):
        self.inputs=inputs
        self.outputs = np.dot(inputs, self.weights) + self.biases
    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)
        
class Activation_LeakyReLU:
    def forward(self,inputs):
        self.inputs = inputs
        self.outputs = np.where(inputs>0, inputs, 0.001*inputs)
    def backward(self, dvalues):
        self.dinputs = dvalues * np.where(self.inputs>0, 1, 0.001)

class Activation_Sigmoid:
    def forward(self, inputs):
        self.inputs = inputs
        self.outputs = 1/(1 + np.exp(-inputs)) 
        
class Sigmoid_Loss_CrossEntropy:
    def backward(self, sigmoid_outputs, Y_train):
        y_true = Y_train.reshape(-1,1)
        self.dinputs = sigmoid_outputs - y_true
        kanser_agirligi = 3.0
        kanser_indexleri = (Y_train == 1)
        self.dinputs[kanser_indexleri] *= kanser_agirligi
        self.dinputs /= len(y_true)
        
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_accuracy = []  
all_y_test = []
all_prob_ensemble = []      
learning_rate = 0.02
Epochs = 10000

for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
    X_train, x_test = X[train_index], X[test_index]
    Y_train, y_test = y[train_index], y[test_index]
    
    poly = PolynomialFeatures()
    X_train_ann = poly.fit_transform(X_train)
    x_test_ann = poly.transform(x_test)
    
    scaler_ann = StandardScaler()
    X_train_ann = scaler_ann.fit_transform(X_train_ann)
    x_test_ann = scaler_ann.transform(x_test_ann)
    
    scaler_xgb = StandardScaler()
    X_train_xgb = scaler_xgb.fit_transform(X_train)
    x_test_xgb = scaler_xgb.transform(x_test)
    
    scaler_ada = StandardScaler()
    X_train_ada = scaler_ada.fit_transform(X_train)
    x_test_ada = scaler_ada.transform(x_test)
    
    layer1 = Layer_Dense(X_train_ann.shape[1],32)
    layer2 = Layer_Dense(32, 32)
    layer3 = Layer_Dense(32, 1)
    A_ReLu1 = Activation_LeakyReLU()
    A_ReLu2 = Activation_LeakyReLU()
    A_Sigmoid = Activation_Sigmoid()
    loss_grad = Sigmoid_Loss_CrossEntropy()
    
    for epoch in range(Epochs):
        
        layer1.forward(X_train_ann)
        A_ReLu1.forward(layer1.outputs)
        layer2.forward(A_ReLu1.outputs)
        A_ReLu2.forward(layer2.outputs)
        layer3.forward(A_ReLu2.outputs)
        A_Sigmoid.forward(layer3.outputs)
        
        y_true = Y_train.reshape(-1, 1)
        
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
        
    xgb = XGBClassifier(objective = 'binary:logistic',
                        learning_rate = 0.5,
                        max_depth = 5,
                        n_estimators = 180)
    
    xgb.fit(X_train_xgb, Y_train)     
    
    base_classifier = DecisionTreeClassifier(max_depth=1)
    
    ada_boost_classifier = AdaBoostClassifier(base_classifier, 
                                              n_estimators=50, 
                                              learning_rate=1, 
                                              random_state=42)
    
    ada_boost_classifier.fit(X_train_ada, Y_train)
        
    layer1.forward(x_test_ann)
    A_ReLu1.forward(layer1.outputs)
    layer2.forward(A_ReLu1.outputs)
    A_ReLu2.forward(layer2.outputs)
    layer3.forward(A_ReLu2.outputs)
    A_Sigmoid.forward(layer3.outputs)
        
    prob_ann  = A_Sigmoid.outputs.flatten()
    prob_xgb = xgb.predict_proba(x_test_xgb)[:,1]
    prob_ada = ada_boost_classifier.predict_proba(x_test_ada)[:,1]
    
    prob_ensemble = ((prob_ann*0.33)+(prob_xgb*0.34)+(prob_ada*0.33))
    
    all_y_test.extend(y_test)
    all_prob_ensemble.extend(prob_ensemble)
        
    final_predictions = (prob_ensemble >= 0.30).astype(int)
        
    fold_acc = accuracy_score(y_test, final_predictions)
    fold_accuracy.append(fold_acc)
        
    tn, fp, fn, tp = confusion_matrix(y_test, final_predictions).ravel()
        
    print(f"toplam test edilen: {len(y_test)}")
    print(f"iyi huylu olup iyi huylu tespit edilen(TN): {tn}")
    print(f"iyi huylu olup kötü huylu tespit edilen(FP): {fp}")
    print(f"kötü huylu olup iyi huylu tespit edilen(FN): {fn}")
    print(f"kötü huylu olup kötü huylu tespit edilen(TP): {tp}")
    print(f"Accuracy {fold_accuracy[fold]*100:.2f}")
    print("\n")
        
    analysis = classification_report(y_test, final_predictions, target_names=["benign (0)", "Malignant (1)"])
    print(analysis)
        
        
print(f"Average accuracy: %{np.mean(fold_accuracy)*100:.2f}")

fpr, tpr, thresholds = roc_curve(all_y_test, all_prob_ensemble)

# AUC değerini hesapla
roc_auc = auc(fpr, tpr)

# Grafiği Çizdir
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Custom Ensemble (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Şans Çizgisi')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı (False Positive Rate)')
plt.ylabel('Gerçek Pozitif Oranı (True Positive Rate)')
plt.title('Custom Ensemble Algoritması ROC Eğrisi (5-Fold CV)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()
        
        
        
        
                    
        
        
        
        
        
        
        
        
        
        
        
        
        

        
        
        
        
        
        
        
                    
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        