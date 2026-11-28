# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 14:15:20 2026

@author: fatih
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

np.random.seed(42)
veriler = pd.read_csv("data-selected-columns.csv")

X = veriler.iloc[:,2:].values
y = veriler.iloc[:,1].values

le = LabelEncoder()
y = le.fit_transform(y)

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_accuracy = [] 
all_y_test = []
all_prob_ensemble = []  

for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
    X_train, x_test = X[train_index], X[test_index]
    Y_train, y_test = y[train_index], y[test_index]
    
    scaler_ada = StandardScaler()
    X_train_ada = scaler_ada.fit_transform(X_train)
    x_test_ada = scaler_ada.transform(x_test)
    
    base_classifier = DecisionTreeClassifier(max_depth=1)
    
    ada_boost_classifier = AdaBoostClassifier(base_classifier, 
                                              n_estimators=50, 
                                              learning_rate=1, 
                                              random_state=42)
    
    ada_boost_classifier.fit(X_train_ada, Y_train)
    
    prob_ada = ada_boost_classifier.predict(x_test_ada)
    all_y_test.extend(y_test)
    all_prob_ensemble.extend(prob_ada)
    
    prob_ada = (prob_ada >= 0.30).astype(int)
    
    fold_acc = accuracy_score(y_test, prob_ada)
    fold_accuracy.append(fold_acc)
    
    tn, fp, fn, tp = confusion_matrix(y_test, prob_ada).ravel()
        
    print(f"toplam test edilen: {len(y_test)}")
    print(f"iyi huylu olup iyi huylu tespit edilen(TN): {tn}")
    print(f"iyi huylu olup kötü huylu tespit edilen(FP): {fp}")
    print(f"kötü huylu olup iyi huylu tespit edilen(FN): {fn}")
    print(f"kötü huylu olup kötü huylu tespit edilen(TP): {tp}")
        
    analysis = classification_report(y_test, prob_ada, target_names=["benign (0)", "Malignant (1)"])
    print(analysis)
    
    print(f"Accuracy {fold_accuracy[fold]*100:.2f}")
    print("\n")
print(f"Average accuracy: %{np.mean(fold_accuracy)*100:.2f}")
    
fpr, tpr, thresholds = roc_curve(all_y_test, all_prob_ensemble)

# AUC değerini hesapla
roc_auc = auc(fpr, tpr)

# Grafiği Çizdir
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AdaBoost (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Şans Çizgisi')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı (False Positive Rate)')
plt.ylabel('Gerçek Pozitif Oranı (True Positive Rate)')
plt.title('AdaBoost Algoritması ROC Eğrisi (5-Fold CV)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()      
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    