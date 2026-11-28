# -*- coding: utf-8 -*-
"""
Created on Fri Sep 25 11:43:06 2026

@author: fatih
"""
from flask import Flask, request, jsonify
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
import xgboost
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

app = Flask(__name__)


veriler = pd.read_csv("data-selected-columns.csv")

X = veriler.iloc[:,2:]
y = veriler.iloc[:,1]
le = LabelEncoder()
scaler = StandardScaler()
y = le.fit_transform(y)

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kFold_skorlari = []
all_y_test = []
all_prob_ensemble = []  
kanser_cesitleri = ["Benign", "malignant"]


for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
    X_train, x_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, y_test = y[train_index], y[test_index] 
    
    X_train = scaler.fit_transform(X_train)
    x_test = scaler.transform(x_test)
        
    xgb = XGBClassifier(objective = 'binary:logistic',
                        learning_rate = 0.5,
                        max_depth = 5, 
                        n_estimators = 180)
    
    xgb.fit(X_train,Y_train)
    
    olasiliklar = xgb.predict_proba(x_test)[:,1]
    preds = (olasiliklar >= 0.3).astype(int)
    all_y_test.extend(y_test)
    all_prob_ensemble.extend(olasiliklar)
    
    accuracy = accuracy_score(y_test, preds)
    
    kFold_skorlari.append(accuracy)
    
    print(f"Fold: {fold+1} accuracy: {accuracy*100:.2f}%")
    
    print(f"toplam  test edilenlerin sayisi: {len(y_test)}")
    
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    
    print(f"iyi huylu olup iyi huylu tespit edilen(tn): {tn}")
    print(f"iyi huylu olup kötü huylu tespit edilen(fp): {fp}")
    print(f"kötü huylu olup iyi huylu tespit edilen(fn): {fn}")
    print(f"kötü huylu olup kötü huylu tespit edilen(tp): {tp}")
    
    analysis = classification_report(y_test, preds, target_names=["Benign(0)", "Malignant(1)"])
    print(analysis)

fpr, tpr, thresholds = roc_curve(all_y_test, all_prob_ensemble)

# AUC değerini hesapla
roc_auc = auc(fpr, tpr)

# Grafiği Çizdir
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'XGBoost (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Şans Çizgisi')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı (False Positive Rate)')
plt.ylabel('Gerçek Pozitif Oranı (True Positive Rate)')
plt.title('XGBoost Algoritması ROC Eğrisi (5-Fold CV)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()    
    
    
    
